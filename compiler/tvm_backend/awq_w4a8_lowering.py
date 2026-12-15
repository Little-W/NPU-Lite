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
import struct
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
MQR4_V2_MAGIC = 0x3452514D
MQR4_V2_PROFILE_VERSION = 2
MQR4_V2_GROUP_SIZE = 128
MQR4_V2_HEADER_BYTES = 64
MQR4_V2_ENTRY_BYTES = 8
MQR4_V3_PROFILE_VERSION = 3
MQR4_V3_ENTRY_BYTES = 4
MQR4_V2_STATE_BYTES = 64
M4TS_STATIC_OUTPUT_SCALE = 1 << 1
MQR4_V2_SUMMARY_BYTES = 32
# Two 64-byte compact-C banks let the Direct producer for group g+1 overlap
# the MQR4 consumer of group g.  Hardware keeps accepting legacy 64-byte
# single-bank descriptors, while newly compiled graphs select ping-pong mode.
MQR4_V2_DIRECT_SCRATCH_BYTES = 128
MQR4_TILED_DESC_VERSION = 3
MQR4_BATCH_DESC_VERSION = 4
MQR4_TILED_WIDE_BYTES = 8


def pack_mqr4_v2_fixed_profile(
    weight_scales: np.ndarray, signed_zero_points: np.ndarray, *,
    logical_n: int | None = None,
) -> bytes:
    """Pack the integer-only MQR4 v2 static weight-scale profile.

    Entries are little-endian ``{int32 M_W, uint8 N_W, int8 zp, 0, 0}``.
    The activation scale is deliberately absent: DYNAMIC_A8 publishes its
    Q31 ``M_A/N_A`` once per token in M4TS.
    """

    scales = np.asarray(weight_scales, dtype=np.float64)
    zero_points = np.asarray(signed_zero_points)
    if scales.ndim != 2 or scales.shape != zero_points.shape or scales.size == 0:
        raise QuantizationContractError(
            "MQR4 v2 scales and zero points must have one common [groups,N] shape"
        )
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise QuantizationContractError("MQR4 v2 scales must be positive and finite")
    if np.any(zero_points < -8) or np.any(zero_points > 7):
        raise QuantizationContractError("MQR4 v2 signed zero point must fit INT4")
    groups, tile_columns = (int(scales.shape[0]), int(scales.shape[1]))
    n = tile_columns if logical_n is None else int(logical_n)
    if n < tile_columns:
        raise QuantizationContractError("MQR4 v2 logical N cannot be smaller than its tile")
    header = [
        MQR4_V2_MAGIC, MQR4_V2_PROFILE_VERSION, MQR4_V2_GROUP_SIZE,
        groups, n, 0, 0, MQR4_V2_ENTRY_BYTES,
    ] + [0] * 8
    result = bytearray(struct.pack("<16I", *header))
    for group in range(groups):
        for column in range(tile_columns):
            multiplier, shift = matrix_fixed_point(float(scales[group, column]))
            result.extend(struct.pack(
                "<iBbBB", multiplier, shift,
                int(zero_points[group, column]), 0, 0,
            ))
    return bytes(result)


def pack_mqr4_v2_tiled_profiles(
    weight_scales: np.ndarray, signed_zero_points: np.ndarray
) -> tuple[bytes, tuple[int, ...]]:
    """Pack independent tile-local profiles in output-tile-major order."""

    scales = np.asarray(weight_scales)
    zero_points = np.asarray(signed_zero_points)
    if scales.ndim != 2 or scales.shape != zero_points.shape or scales.size == 0:
        raise QuantizationContractError(
            "MQR4 v2 scales and zero points must have one common [groups,N] shape"
        )
    n = int(scales.shape[1])
    image = bytearray()
    offsets: list[int] = []
    for base in range(0, n, 16):
        offsets.append(len(image))
        image.extend(pack_mqr4_v2_fixed_profile(
            scales[:, base:base + 16], zero_points[:, base:base + 16],
            logical_n=n,
        ))
    return bytes(image), tuple(offsets)


def pack_mqr4_v3_fixed_profile(
    weight_scales: np.ndarray, signed_zero_points: np.ndarray, *,
    logical_n: int | None = None,
) -> bytes:
    """Pack the lossless 32-bit MQR4 fixed-point profile.

    The profiled Q31 contract guarantees bit 30 is one and bits 6:0 are zero.
    A tile-local base shift makes the remaining shift fit four bits.  Each
    entry is ``{shift_delta[3:0], zp[3:0], 0, M[29:7]}``, preserving the exact
    multiplier used by v2 while placing two output columns in one L1 beat.
    """

    scales = np.asarray(weight_scales, dtype=np.float64)
    zero_points = np.asarray(signed_zero_points)
    if scales.ndim != 2 or scales.shape != zero_points.shape or scales.size == 0:
        raise QuantizationContractError(
            "MQR4 v3 scales and zero points must have one common [groups,N] shape"
        )
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise QuantizationContractError("MQR4 v3 scales must be positive and finite")
    if np.any(zero_points < -8) or np.any(zero_points > 7):
        raise QuantizationContractError("MQR4 v3 signed zero point must fit INT4")
    groups, tile_columns = (int(scales.shape[0]), int(scales.shape[1]))
    n = tile_columns if logical_n is None else int(logical_n)
    if n < tile_columns:
        raise QuantizationContractError("MQR4 v3 logical N cannot be smaller than its tile")
    fixed = [
        [matrix_fixed_point(float(scales[group, column]))
         for column in range(tile_columns)]
        for group in range(groups)
    ]
    shifts = [item[1] for row in fixed for item in row]
    base_shift = min(shifts)
    if max(shifts) - base_shift > 15:
        raise QuantizationContractError(
            "MQR4 v3 tile shift span exceeds the four-bit delta"
        )
    header = [
        MQR4_V2_MAGIC, MQR4_V3_PROFILE_VERSION, MQR4_V2_GROUP_SIZE,
        groups, n, base_shift, 0, MQR4_V3_ENTRY_BYTES,
    ] + [0] * 8
    result = bytearray(struct.pack("<16I", *header))
    for group in range(groups):
        for column in range(tile_columns):
            multiplier, shift = fixed[group][column]
            if (multiplier & (1 << 30)) == 0 or multiplier & 0x7F:
                raise QuantizationContractError(
                    "MQR4 v3 requires normalized Q31 with seven zero LSBs"
                )
            word = (
                ((multiplier >> 7) & 0x7FFFFF)
                | ((int(zero_points[group, column]) & 0xF) << 24)
                | ((shift - base_shift) << 28)
            )
            result.extend(struct.pack("<I", word))
        # A compact group remains an independent 64-bit L1 stream.  Pad an
        # odd final column so the next group never starts in the upper half
        # of the preceding group's beat.
        if tile_columns & 1:
            result.extend(bytes(MQR4_V3_ENTRY_BYTES))
    return bytes(result)


def pack_mqr4_v3_tiled_profiles(
    weight_scales: np.ndarray, signed_zero_points: np.ndarray
) -> tuple[bytes, tuple[int, ...]]:
    """Pack compact tile-local profiles in output-tile-major order."""

    scales = np.asarray(weight_scales)
    zero_points = np.asarray(signed_zero_points)
    if scales.ndim != 2 or scales.shape != zero_points.shape or scales.size == 0:
        raise QuantizationContractError(
            "MQR4 v3 scales and zero points must have one common [groups,N] shape"
        )
    n = int(scales.shape[1])
    image = bytearray()
    offsets: list[int] = []
    for base in range(0, n, 16):
        offsets.append(len(image))
        image.extend(pack_mqr4_v3_fixed_profile(
            scales[:, base:base + 16], zero_points[:, base:base + 16],
            logical_n=n,
        ))
    return bytes(image), tuple(offsets)


def reorder_mqr4_v2_weight_panels(
    group_major_panels: bytes, *, group_count: int, n: int
) -> bytes:
    """Reorder 1 KiB panels from ``[group,tile]`` to ``[tile,group]``."""

    if group_count <= 0 or n <= 0:
        raise QuantizationContractError("MQR4 v2 weight shape must be positive")
    tiles = (n + 15) // 16
    expected = group_count * tiles * 1024
    if len(group_major_panels) != expected:
        raise QuantizationContractError(
            f"MQR4 v2 panel image must contain exactly {expected} bytes"
        )
    result = bytearray(expected)
    target = 0
    for tile in range(tiles):
        for group in range(group_count):
            source = (group * tiles + tile) * 1024
            result[target:target + 1024] = group_major_panels[source:source + 1024]
            target += 1024
    return bytes(result)


def mqr4_v2_l1_capacity(k: int, n: int) -> dict[str, int]:
    """Return the resident MQR4 v2 L1 allocation and its components.

    Wide accumulators and their common exponents remain in L1 across the
    ACCUM/REDUCE/FINAL phases.  Spilling these arrays to DDR after every tile
    only saved a few tens of KiB while adding four DMA commands per tile and
    rereading data that the following FINAL phase consumes immediately.
    """

    if k < 256 or k > 4864 or k % 128 or n <= 0:
        raise QuantizationContractError("invalid MQR4 v2 K/N capacity query")
    groups = k // 128
    tiles = (n + 15) // 16
    components = {
        "source": k * 4,
        "activation_codes": k,
        "weights": groups * 1024,
        "profile": MQR4_V2_HEADER_BYTES + groups * min(n, 16) * 8,
        "wide": min(n, 16) * MQR4_TILED_WIDE_BYTES,
        "common_shifts": min(n, 16),
        # ACCUM reuses the 1x16 Direct engine and therefore needs two compact
        # INT32 C images (2 x 16 lanes x 4 bytes).  FINAL overwrites the leading
        # tile_columns x INT16 bytes before the output DMA runs.
        "output": MQR4_V2_DIRECT_SCRATCH_BYTES,
        "state": MQR4_V2_STATE_BYTES,
        "summaries": tiles * MQR4_V2_SUMMARY_BYTES,
        "output_scale": 4,
    }
    components["total"] = sum(components.values())
    components["fits_one_mib"] = int(components["total"] <= (1 << 20))
    resident_total = (components["total"] - components["wide"] -
                      components["common_shifts"] +
                      n * MQR4_TILED_WIDE_BYTES + n)
    components["resident_total"] = resident_total
    components["resident_fits_one_mib"] = int(resident_total <= (1 << 20))
    return components


def pack_m4ts_v2_initial_state(
    *, total_tiles: int, clipping_ratio: float,
    source_scale: float | None = None,
    flags: int = 0,
) -> bytes:
    """Build the 64-byte pre-DYNAMIC_A8 M4TS image.

    ``flags`` is normally zero. Specialized fused producers may reserve a
    documented mode bit while still publishing A8_READY on completion.
    """

    clip = float(clipping_ratio)
    if isinstance(total_tiles, bool) or not isinstance(total_tiles, int) or total_tiles <= 0:
        raise QuantizationContractError("M4TS total_tiles must be positive")
    if not math.isfinite(clip) or not 0.0 < clip <= 1.0:
        raise QuantizationContractError("M4TS clipping_ratio must be in (0,1]")
    if source_scale is not None and (
        not math.isfinite(float(source_scale)) or float(source_scale) <= 0.0
    ):
        raise QuantizationContractError("M4TS source_scale must be positive and finite")
    if (isinstance(flags, bool) or not isinstance(flags, int) or
            flags not in (0, M4TS_STATIC_OUTPUT_SCALE)):
        raise QuantizationContractError(
            "M4TS flags must be zero or STATIC_OUTPUT_SCALE"
        )
    state = bytearray(MQR4_V2_STATE_BYTES)
    struct.pack_into("<IIII", state, 0, 0x5354344D, 2, flags, total_tiles)
    if source_scale is not None:
        struct.pack_into("<f", state, 16, float(source_scale))
    struct.pack_into("<f", state, 20, clip)
    return bytes(state)


def build_mqr4_v2_tiled_document(
    *, name: str, k: int, n: int,
    source_ddr: int, weight_ddr: int, profile_ddr: int,
    state_ddr: int, output_ddr: int, descriptor_ddr: int,
    wide_spill_ddr: int, shift_spill_ddr: int,
    source_l1: int, weight_l1: int, profile_l1: int,
    state_l1: int, codes_l1: int, wide_l1: int,
    shifts_l1: int, summaries_l1: int, output_l1: int,
    output_scale_l1: int,
    weight_l1_alt: int | None = None,
    profile_l1_alt: int | None = None,
    output_l1_alt: int | None = None,
    final_output_l1: int | None = None,
    profile_entry_bytes: int = MQR4_V2_ENTRY_BYTES,
    batch_rows: int = 1,
    panel_batch_tiles: int = 1,
) -> dict[str, Any]:
    """Create an assembler-ready, explicit-DMA MQR4 Linear graph.

    The graph stages every Matrix boundary tensor in L1, runs external
    Complex DYNAMIC_A8, then ACCUM tiles, one REDUCE, FINAL tiles, and an
    explicit output DMA.  ``output_l1_alt`` lets a downstream epilogue keep
    alternating tile scratch live while Matrix advances to the next tile.
    ``final_output_l1`` instead places every FINAL result in one contiguous
    INT16 vector while leaving ACCUM on the small alternating scratch.  That
    layout lets DMA and Complex consume up to 256 columns per command without
    changing the Matrix descriptor ABI.
    Wide accumulators and common shifts stay resident
    in L1 for the whole Linear whenever the complete arrays fit. ``batch_rows``
    optionally emits the bounded v4 form, sharing panels across 2..4 rows
    while keeping row-local quantization state and accumulators. Very wide
    outputs such as LM-head retain the tile-local DDR spill fallback through
    ``wide_spill_ddr`` and ``shift_spill_ddr`` in single-row mode. Batch mode
    requires a resident wide working set and contiguous final-output buffer.
    No CPU summary reduction is represented.
    """

    if not name or k < 256 or k > 4864 or k % MQR4_V2_GROUP_SIZE:
        raise QuantizationContractError("MQR4 v2 requires a name and K=256..4864 divisible by 128")
    if n <= 0:
        raise QuantizationContractError("MQR4 v2 N must be positive")
    if (isinstance(batch_rows, bool) or not isinstance(batch_rows, int)
            or not 1 <= batch_rows <= 4):
        raise QuantizationContractError("MQR4 batch_rows must be in 1..4")
    if (isinstance(panel_batch_tiles, bool)
            or not isinstance(panel_batch_tiles, int)
            or not 1 <= panel_batch_tiles <= 16):
        raise QuantizationContractError(
            "MQR4 panel_batch_tiles must be in 1..16"
        )
    batch_mode = batch_rows > 1
    if batch_mode and n % 8:
        raise QuantizationContractError("MQR4 batch mode requires N divisible by eight for row-aligned shifts")
    if profile_entry_bytes not in (MQR4_V2_ENTRY_BYTES, MQR4_V3_ENTRY_BYTES):
        raise QuantizationContractError("MQR4 profile entry must be 4 or 8 bytes")
    if final_output_l1 is not None and (
        isinstance(final_output_l1, bool)
        or not isinstance(final_output_l1, int)
        or final_output_l1 < 0
        or final_output_l1 & 0xf
        or final_output_l1 + n * batch_rows * 2 > (1 << 20)
    ):
        raise QuantizationContractError(
            "MQR4 contiguous FINAL output must be 16-byte aligned inside 1 MiB L1"
        )
    tiles = (n + 15) // 16
    groups = k // 128
    weight_bytes = groups * tiles * 1024
    profile_tile_bytes = []
    for tile in range(tiles):
        columns = min(16, n - tile * 16)
        group_bytes = columns * profile_entry_bytes
        if profile_entry_bytes == MQR4_V3_ENTRY_BYTES:
            group_bytes = ((columns + 1) // 2) * 8
        profile_tile_bytes.append(MQR4_V2_HEADER_BYTES + groups * group_bytes)
    profile_offsets: list[int] = []
    profile_bytes = 0
    for size in profile_tile_bytes:
        profile_offsets.append(profile_bytes)
        profile_bytes += size
    capacity = mqr4_v2_l1_capacity(k, n)
    if not capacity["fits_one_mib"]:
        raise QuantizationContractError("MQR4 v2 tile-local working set exceeds 1 MiB L1")
    resident_wide = capacity["resident_fits_one_mib"] != 0
    if batch_mode and not resident_wide:
        raise QuantizationContractError(
            "MQR4 batch mode requires resident wide accumulators in L1"
        )
    if batch_mode and final_output_l1 is None:
        raise QuantizationContractError(
            "MQR4 batch mode requires contiguous final_output_l1"
        )
    if (weight_l1_alt is None) != (profile_l1_alt is None):
        raise QuantizationContractError(
            "MQR4 v2 weight/profile alternate buffers must be configured together"
        )
    double_buffer = weight_l1_alt is not None
    if panel_batch_tiles > 1 and not double_buffer:
        raise QuantizationContractError(
            "MQR4 grouped panel prefetch requires two L1 panel banks"
        )
    if panel_batch_tiles > 1:
        bank_tiles = min(panel_batch_tiles, tiles)
        weight_span = bank_tiles * groups * 1024
        profile_span = sum(profile_tile_bytes[:bank_tiles])
        bank_ranges = [
            (int(weight_l1), int(weight_l1) + weight_span, "weight[0]"),
            (int(weight_l1_alt), int(weight_l1_alt) + weight_span,
             "weight[1]"),
            (int(profile_l1), int(profile_l1) + profile_span, "profile[0]"),
            (int(profile_l1_alt), int(profile_l1_alt) + profile_span,
             "profile[1]"),
        ]
        for start, stop, label in bank_ranges:
            if start < 0 or start & 0xF or stop > (1 << 20):
                raise QuantizationContractError(
                    f"MQR4 grouped {label} panel buffer is outside aligned 1 MiB L1"
                )
        for index, (start, stop, label) in enumerate(bank_ranges):
            for other_start, other_stop, other_label in bank_ranges[:index]:
                if start < other_stop and stop > other_start:
                    raise QuantizationContractError(
                        f"MQR4 grouped L1 buffers overlap: {other_label} and {label}"
                    )
    tensors: dict[str, dict[str, Any]] = {}

    def tensor(key: str, address: int, space: str, dtype: str, size: int) -> None:
        tensors[key] = {"addr": address, "space": space, "dtype": dtype,
                        "region_bytes": size}

    # Byte aliases make DMA counts unambiguous while Matrix consumes the
    # same addresses with their architectural dtypes.
    for suffix, ddr, l1, size in (
        ("source", source_ddr, source_l1, k * 4 * batch_rows),
        ("state", state_ddr, state_l1, MQR4_V2_STATE_BYTES * batch_rows),
    ):
        tensor(f"{suffix}_ddr_bytes", ddr, "ddr", "int8", size)
        tensor(f"{suffix}_l1_bytes", l1, "l1", "int8", size)
    tensor("source", source_l1, "l1", "int32", k * 4 * batch_rows)
    tensor("state", state_l1, "l1", "int8", MQR4_V2_STATE_BYTES * batch_rows)
    tensor("codes", codes_l1, "l1", "int8", k * batch_rows)
    tensor("summaries", summaries_l1, "l1", "int32",
           tiles * MQR4_V2_SUMMARY_BYTES * batch_rows)
    tensor("output_scale", output_scale_l1, "l1", "int32", 4 * batch_rows)
    batch_descriptor_index = batch_rows if batch_mode else 1
    for tile in range(tiles):
        columns = min(16, n - tile * 16)
        base = tile * 16
        if panel_batch_tiles > 1:
            bank = (tile // panel_batch_tiles) & 1
            tile_weight_l1 = (
                int(weight_l1_alt) if bank else int(weight_l1)
            ) + (tile % panel_batch_tiles) * groups * 1024
            profile_bank_base = (
                int(profile_l1_alt) if bank else int(profile_l1)
            )
            batch_start = tile - (tile % panel_batch_tiles)
            tile_profile_l1 = profile_bank_base + sum(
                profile_tile_bytes[index]
                for index in range(batch_start, tile)
            )
        else:
            tile_weight_l1 = (
                int(weight_l1_alt) if double_buffer and tile & 1 else weight_l1
            )
            tile_profile_l1 = (
                int(profile_l1_alt) if double_buffer and tile & 1 else profile_l1
            )
        tensor(f"weight_ddr_{tile}_bytes", weight_ddr + tile * groups * 1024,
               "ddr", "int8", groups * 1024)
        tensor(f"weight_l1_{tile}_bytes", tile_weight_l1,
               "l1", "int8", groups * 1024)
        tensor(f"weight_{tile}", tile_weight_l1,
               "l1", "int4", groups * 1024)
        tensor(f"profile_ddr_{tile}_bytes", profile_ddr + profile_offsets[tile],
               "ddr", "int8", profile_tile_bytes[tile])
        tensor(f"profile_l1_{tile}_bytes", tile_profile_l1,
               "l1", "int8", profile_tile_bytes[tile])
        tensor(f"profile_{tile}", tile_profile_l1,
               "l1", "int4", profile_tile_bytes[tile])
        tile_wide_l1 = (wide_l1 + base * MQR4_TILED_WIDE_BYTES
                        if resident_wide else wide_l1)
        tile_shifts_l1 = shifts_l1 + base if resident_wide else shifts_l1
        tensor(f"wide_{tile}", tile_wide_l1,
               "l1", "int32", columns * MQR4_TILED_WIDE_BYTES +
               (batch_rows - 1) * n * MQR4_TILED_WIDE_BYTES)
        tensor(f"shifts_{tile}", tile_shifts_l1,
               "l1", "int8", columns + (batch_rows - 1) * n)
        if not resident_wide:
            tensor(f"wide_l1_{tile}_bytes", wide_l1,
                   "l1", "int8", columns * MQR4_TILED_WIDE_BYTES)
            tensor(f"wide_ddr_{tile}_bytes",
                   wide_spill_ddr + base * MQR4_TILED_WIDE_BYTES,
                   "ddr", "int8", columns * MQR4_TILED_WIDE_BYTES)
            tensor(f"shifts_l1_{tile}_bytes", shifts_l1,
                   "l1", "int8", columns)
            tensor(f"shifts_ddr_{tile}_bytes", shift_spill_ddr + base,
                   "ddr", "int8", columns)
        tile_output_l1 = (
            int(output_l1_alt) if output_l1_alt is not None and tile & 1
            else output_l1
        )
        tensor(f"output_{tile}", tile_output_l1, "l1", "int16",
               MQR4_V2_DIRECT_SCRATCH_BYTES)
        tile_final_l1 = (
            int(final_output_l1) + base * 2
            if final_output_l1 is not None else tile_output_l1
        )
        if final_output_l1 is not None:
            tensor(f"final_output_{tile}", tile_final_l1, "l1", "int16",
                   columns * 2 + (batch_rows - 1) * n * 2)
        tensor(f"output_l1_{tile}_bytes", tile_final_l1, "l1", "int8",
               (columns * 2 + (batch_rows - 1) * n * 2)
               if final_output_l1 is not None
               else MQR4_V2_DIRECT_SCRATCH_BYTES)
        tensor(f"output_ddr_{tile}_bytes", output_ddr + base * 2,
               "ddr", "int8", columns * 2)

    operations: list[dict[str, Any]] = []
    previous_dma: str | None = None
    for suffix, size in (("source", k * 4 * batch_rows),
                         ("state", MQR4_V2_STATE_BYTES * batch_rows)):
        operation: dict[str, Any] = {
            "name": f"{name}_dma_{suffix}", "engine": "dma", "opcode": "COPY_1D",
            "fields": {"common": {"src0": f"{suffix}_ddr_bytes",
                                    "dst": f"{suffix}_l1_bytes"},
                       "dma": {"shape": [size], "count": size}},
        }
        if previous_dma is not None:
            operation["depends_on"] = [previous_dma]
        operations.append(operation)
        previous_dma = operation["name"]
    dynamic_rows = range(batch_rows) if batch_mode else range(1)
    previous_dynamic = f"{name}_dma_state"
    for row in dynamic_rows:
        if batch_mode:
            tensor(f"source_row_{row}", source_l1 + row * k * 4,
                   "l1", "int32", k * 4)
            tensor(f"state_row_{row}", state_l1 + row * MQR4_V2_STATE_BYTES,
                   "l1", "int8", MQR4_V2_STATE_BYTES)
            tensor(f"codes_row_{row}", codes_l1 + row * k,
                   "l1", "int8", k)
        source_name = f"source_row_{row}" if batch_mode else "source"
        state_name = f"state_row_{row}" if batch_mode else "state"
        codes_name = f"codes_row_{row}" if batch_mode else "codes"
        dynamic_name = (f"{name}_dynamic_a8_{row}" if batch_mode
                        else f"{name}_dynamic_a8")
        operations.append({
            "name": dynamic_name, "engine": "complex", "opcode": "DYNAMIC_A8",
            "depends_on": [previous_dynamic],
            "fields": {"common": {"src0": source_name, "src1": state_name,
                                    "dst": codes_name},
                       "complex": {"descriptor_addr": descriptor_ddr + 256 * row,
                                   "rows": 1, "length": k}},
        })
        previous_dynamic = dynamic_name
    previous = previous_dynamic
    buffer_consumer: list[str | None] = [None, None]

    def append_panel_batch_dma(batch_index: int, dependencies: list[str]) -> str:
        batch_start = batch_index * panel_batch_tiles
        batch_stop = min(tiles, batch_start + panel_batch_tiles)
        bank = batch_index & 1
        panel_count = batch_stop - batch_start
        weight_count = panel_count * groups * 1024
        profile_count = sum(profile_tile_bytes[batch_start:batch_stop])
        weight_bank = int(weight_l1_alt) if bank else int(weight_l1)
        profile_bank = int(profile_l1_alt) if bank else int(profile_l1)
        weight_name = f"weight_ddr_batch_{batch_index}_bytes"
        weight_l1_name = f"weight_l1_batch_{batch_index}_bytes"
        profile_name = f"profile_ddr_batch_{batch_index}_bytes"
        profile_l1_name = f"profile_l1_batch_{batch_index}_bytes"
        tensor(weight_name,
               weight_ddr + batch_start * groups * 1024,
               "ddr", "int8", weight_count)
        tensor(weight_l1_name, weight_bank, "l1", "int8", weight_count)
        tensor(profile_name,
               profile_ddr + profile_offsets[batch_start],
               "ddr", "int8", profile_count)
        tensor(profile_l1_name, profile_bank, "l1", "int8", profile_count)
        weight_op = {
            "name": f"{name}_dma_weight_batch_{batch_index}",
            "engine": "dma", "opcode": "COPY_1D",
            "depends_on": list(dependencies),
            "fields": {"common": {"src0": weight_name,
                                    "dst": weight_l1_name},
                       "dma": {"shape": [weight_count],
                               "count": weight_count}},
        }
        profile_op = {
            "name": f"{name}_dma_profile_batch_{batch_index}",
            "engine": "dma", "opcode": "COPY_1D",
            "depends_on": [weight_op["name"]],
            "fields": {"common": {"src0": profile_name,
                                    "dst": profile_l1_name},
                       "dma": {"shape": [profile_count],
                               "count": profile_count}},
        }
        operations.extend((weight_op, profile_op))
        return profile_op["name"]

    panel_batch_ready: dict[int, str] = {}
    if panel_batch_tiles > 1:
        panel_batch_ready[0] = append_panel_batch_dma(
            0, [f"{name}_dma_state"]
        )

    def matrix_phase(phase_name: str, tile: int, descriptor_index: int,
                     depends: list[str]) -> dict[str, Any]:
        base = tile * 16
        columns = min(16, n - base)
        destination = (
            f"final_output_{tile}"
            if phase_name == "final" and final_output_l1 is not None
            else f"output_{tile}"
        )
        matrix_common = {
            "src0": "source", "src1": f"weight_{tile}",
            "src2": f"profile_{tile}", "dst": destination,
            "aux0": "codes", "aux1": f"wide_{tile}",
        }
        continuation = (not batch_mode and
                        phase_name in ("accum", "final") and tile != 0)
        inline_first = (not batch_mode and
                        phase_name in ("reduce", "final") and tile == 0)
        matrix_fields = {
            "descriptor_version": (MQR4_BATCH_DESC_VERSION if batch_mode
                                    else MQR4_TILED_DESC_VERSION),
            "rows": batch_rows,
            "n": n, "k": k, "phase": phase_name,
            "profile_entry_bytes": profile_entry_bytes,
            "tile_column_base": base, "tile_columns": columns,
            "first_tile": tile == 0, "last_tile": tile + 1 == tiles,
            "total_tiles": tiles, "common_shifts": f"shifts_{tile}",
            "output_scale": "output_scale", "state": "state",
            "summaries": "summaries",
        }
        if not continuation and not inline_first:
            matrix_fields["descriptor_addr"] = (
                descriptor_ddr + 256 * descriptor_index
            )
        return {
            "name": f"{name}_{phase_name}_{tile}", "engine": "matrix",
            "opcode": (
                "MQR4_CONTINUE" if continuation else
                "MQR4_INLINE" if inline_first else
                "MQR4_GEMM"
            ),
            "depends_on": depends,
            "fields": {"common": dict(matrix_common), "matrix": matrix_fields},
        }

    batch_descriptor_index = 1 + batch_rows if batch_mode else 1
    for tile in range(tiles):
        columns = min(16, n - tile * 16)
        buffer_index = tile & 1
        if panel_batch_tiles > 1:
            batch_index = tile // panel_batch_tiles
            batch_start = batch_index * panel_batch_tiles
            if (tile == batch_start + 1
                    and batch_index + 1 < (tiles + panel_batch_tiles - 1)
                    // panel_batch_tiles):
                next_batch = batch_index + 1
                next_bank = next_batch & 1
                dma_dependencies = [
                    buffer_consumer[next_bank]
                    or f"{name}_dma_state"
                ]
                panel_batch_ready[next_batch] = append_panel_batch_dma(
                    next_batch, dma_dependencies
                )
        else:
            for suffix, count in (("weight", groups * 1024),
                                  ("profile", profile_tile_bytes[tile])):
                if double_buffer and suffix == "weight":
                # Both panel banks become available with the state image.  A
                # bank may be refilled only after Matrix has consumed tile-2.
                # Placing tile+1 DMA after tile Matrix in command order lets
                # the independent DMA and Matrix engines run concurrently.
                    dma_dependencies = [
                        buffer_consumer[buffer_index]
                        or f"{name}_dma_state"
                    ]
                else:
                    dma_dependencies = [previous]
                op = {
                    "name": f"{name}_dma_{suffix}_{tile}", "engine": "dma",
                    "opcode": "COPY_1D", "depends_on": dma_dependencies,
                    "fields": {"common": {
                        "src0": f"{suffix}_ddr_{tile}_bytes",
                        "dst": f"{suffix}_l1_{tile}_bytes"},
                        "dma": {"shape": [count], "count": count}},
                }
                operations.append(op)
                previous = op["name"]
        accum = matrix_phase(
            "accum", tile,
            batch_descriptor_index if batch_mode else 1,
            [previous],
        )
        operations.append(accum)
        batch_descriptor_index += int(batch_mode)
        if panel_batch_tiles > 1:
            matrix_dependencies = (
                [previous_dynamic] if tile == 0
                else [f"{name}_accum_{tile - 1}"]
            )
            if tile % panel_batch_tiles == 0:
                matrix_dependencies.append(panel_batch_ready[batch_index])
            accum["depends_on"] = matrix_dependencies
        elif double_buffer:
            matrix_dependencies = [previous]
            if tile == 0:
                matrix_dependencies.append(previous_dynamic)
            else:
                matrix_dependencies.append(f"{name}_accum_{tile - 1}")
            operations[-1]["depends_on"] = matrix_dependencies
            buffer_consumer[buffer_index] = f"{name}_accum_{tile}"
        if (panel_batch_tiles > 1
                and (tile + 1) % panel_batch_tiles == 0):
            buffer_consumer[(tile // panel_batch_tiles) & 1] = (
                f"{name}_accum_{tile}"
            )
        previous = f"{name}_accum_{tile}"
        if not resident_wide:
            for suffix, count in (
                ("wide", columns * MQR4_TILED_WIDE_BYTES),
                ("shifts", columns),
            ):
                op = {
                    "name": f"{name}_dma_{suffix}_spill_{tile}", "engine": "dma",
                    "opcode": "COPY_1D", "depends_on": [previous],
                    "fields": {"common": {
                        "src0": f"{suffix}_l1_{tile}_bytes",
                        "dst": f"{suffix}_ddr_{tile}_bytes"},
                        "dma": {"shape": [count], "count": count}},
                }
                operations.append(op)
                previous = op["name"]
    reduce_op = matrix_phase(
        "reduce", 0,
        batch_descriptor_index if batch_mode else 2,
        [previous],
    )
    batch_descriptor_index += int(batch_mode)
    reduce_op["fields"]["matrix"]["first_tile"] = True
    reduce_op["fields"]["matrix"]["last_tile"] = True
    operations.append(reduce_op)
    previous = f"{name}_reduce_0"
    # FINAL updates shared row state, but its output DMA is not a Matrix
    # dependency when output tiles have distinct storage. Keep the prior
    # FINAL edge and wait only for the last reader of a reused output bank.
    overlap_final_dma = resident_wide and (
        final_output_l1 is not None or (
            output_l1_alt is not None
            and abs(int(output_l1_alt) - int(output_l1)) >= 32
        )
    )
    for tile in range(tiles):
        columns = min(16, n - tile * 16)
        if not resident_wide:
            for suffix, count in (
                ("wide", columns * MQR4_TILED_WIDE_BYTES),
                ("shifts", columns),
            ):
                op = {
                    "name": f"{name}_dma_{suffix}_reload_{tile}", "engine": "dma",
                    "opcode": "COPY_1D", "depends_on": [previous],
                    "fields": {"common": {
                        "src0": f"{suffix}_ddr_{tile}_bytes",
                        "dst": f"{suffix}_l1_{tile}_bytes"},
                        "dma": {"shape": [count], "count": count}},
                }
                operations.append(op)
                previous = op["name"]
        final_dependencies = [previous]
        if overlap_final_dma and final_output_l1 is None and tile >= 2:
            final_dependencies.append(f"{name}_dma_output_{tile - 2}")
        operations.append(matrix_phase(
            "final", tile,
            batch_descriptor_index if batch_mode else 3,
            final_dependencies,
        ))
        batch_descriptor_index += int(batch_mode)
        previous = f"{name}_final_{tile}"
        if batch_mode:
            continue
        output_bytes = columns * 2
        operations.append({
            "name": f"{name}_dma_output_{tile}", "engine": "dma",
            "opcode": "COPY_1D", "depends_on": [previous] + (
                [f"{name}_dma_output_{tile - 1}"]
                if overlap_final_dma and tile > 0 else []
            ),
            "fields": {"common": {
                "src0": f"output_l1_{tile}_bytes",
                "dst": f"output_ddr_{tile}_bytes"},
                "dma": {"shape": [output_bytes], "count": output_bytes}},
        })
        if not overlap_final_dma:
            previous = f"{name}_dma_output_{tile}"
    if batch_mode:
        output_bytes = n * batch_rows * 2
        tensor("batch_output_l1_bytes", int(final_output_l1), "l1", "int8",
               output_bytes)
        tensor("batch_output_ddr_bytes", output_ddr, "ddr", "int8",
               output_bytes)
        operations.append({
            "name": f"{name}_dma_output_batch", "engine": "dma",
            "opcode": "COPY_1D", "depends_on": [previous],
            "fields": {"common": {
                "src0": "batch_output_l1_bytes",
                "dst": "batch_output_ddr_bytes"},
                "dma": {"shape": [output_bytes], "count": output_bytes}},
        })
    return {"schema_version": 1, "target": {"axi_addr_bits": 40},
            "tensors": tensors, "operations": operations}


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
