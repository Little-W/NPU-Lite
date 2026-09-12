"""Lower an MQR4-v2 INT16 result into an FP32 bias epilogue.

MQR4 FINAL deliberately has no bias field.  The frozen instruction set can
still recover the real-valued Linear output without a Matrix extension:

1. DMA sign-extends the tile's INT16 codes to numeric INT32;
2. DMA preloads the compile-time FP32 bias into the destination;
3. Complex FP32_MAC computes ``code * 1.0 * row_scale + bias``.

``row_scale`` is the dynamic power-of-two output scale written by MQR4
REDUCE.  All arithmetic after the widening DMA is the existing binary32 SIMD
path; the host performs no tensor math.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import struct
from typing import Any


class Mqr4BiasEpilogueError(ValueError):
    """The Matrix fragment cannot be converted to the frozen epilogue."""


def _tensor(
    addr: int, space: str, dtype: str, region_bytes: int,
) -> dict[str, Any]:
    return {
        "addr": addr,
        "space": space,
        "dtype": dtype,
        "region_bytes": region_bytes,
    }


def pack_mqr4_bias_epilogue_constants(
    bias: Sequence[float],
) -> tuple[bytes, bytes]:
    """Return raw FP32 bias and the shared 16-lane ``1.0`` vector.

    The package builder writes these byte strings directly into its static
    DDR image.  Converting the checkpoint values here keeps all scalar work
    at compile time and gives every output tile the same feature-broadcast
    multiplicand.
    """

    if len(bias) == 0:
        raise Mqr4BiasEpilogueError("bias must contain at least one value")
    bias_blob = bytearray()
    for index, value in enumerate(bias):
        try:
            converted = float(value)
        except (TypeError, ValueError) as error:
            raise Mqr4BiasEpilogueError(
                f"bias[{index}] must be a finite FP32 value"
            ) from error
        if not math.isfinite(converted):
            raise Mqr4BiasEpilogueError(
                f"bias[{index}] must be a finite FP32 value"
            )
        try:
            bias_blob.extend(struct.pack("<f", converted))
        except OverflowError as error:
            raise Mqr4BiasEpilogueError(
                f"bias[{index}] is outside the FP32 finite range"
            ) from error
    ones_blob = struct.pack("<16I", *([0x3F800000] * 16))
    return bytes(bias_blob), ones_blob


def add_mqr4_v2_bias_epilogue(
    document: Mapping[str, Any],
    *,
    name: str,
    n: int,
    bias_ddr: int,
    ones_ddr: int,
    output_ddr: int,
    widened_l1: int,
    fp32_output_l1: int,
    ones_l1: int,
) -> dict[str, Any]:
    """Replace each INT16 tile store with a hardware FP32 bias epilogue.

    ``document`` must be the result of ``build_mqr4_v2_tiled_document`` for
    the same ``name``.  The input mapping is copied; callers may reuse the
    original INT16-only fragment.  Bias values and the 16-element FP32 ones
    vector are compiler-produced static tensors in DDR.
    """

    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise Mqr4BiasEpilogueError("n must be a positive integer")
    for label, address in {
        "bias_ddr": bias_ddr,
        "ones_ddr": ones_ddr,
        "output_ddr": output_ddr,
        "widened_l1": widened_l1,
        "fp32_output_l1": fp32_output_l1,
        "ones_l1": ones_l1,
    }.items():
        if not isinstance(address, int) or isinstance(address, bool) or address < 0:
            raise Mqr4BiasEpilogueError(f"{label} must be a non-negative integer")
        if address & 0x3f:
            raise Mqr4BiasEpilogueError(f"{label} must be 64-byte aligned")

    tensors = {
        str(key): dict(value)
        for key, value in dict(document.get("tensors", {})).items()
    }
    operations = [dict(item) for item in document.get("operations", [])]
    if not tensors or not operations:
        raise Mqr4BiasEpilogueError("MQR4 document must contain tensors and operations")
    tiles = (n + 15) // 16
    output_scale = tensors.get("output_scale")
    if output_scale is None or output_scale.get("space") != "l1" or \
            int(output_scale.get("addr", -1)) & 0xf:
        raise Mqr4BiasEpilogueError("output_scale must be a 16-byte-aligned L1 tensor")
    # FP32_MAC reads one 16-byte row-scale record although Matrix REDUCE only
    # writes its low FP32 word.
    output_scale["region_bytes"] = max(16, int(output_scale.get("region_bytes", 0)))
    ones_ddr_name = f"{name}_bias_epilogue_ones_ddr"
    ones_l1_name = f"{name}_bias_epilogue_ones_l1"
    widened_name = f"{name}_bias_epilogue_widened"
    fp32_output_name = f"{name}_bias_epilogue_fp32_output"
    tensors[ones_ddr_name] = _tensor(ones_ddr, "ddr", "int32", 64)
    tensors[ones_l1_name] = _tensor(ones_l1, "l1", "int32", 64)
    tensors[widened_name] = _tensor(widened_l1, "l1", "int32", 64)
    tensors[fp32_output_name] = _tensor(
        fp32_output_l1, "l1", "int32", 64
    )

    by_name = {str(item.get("name")): index for index, item in enumerate(operations)}
    final0 = f"{name}_final_0"
    if final0 not in by_name:
        raise Mqr4BiasEpilogueError(f"missing {final0}")
    original_dependencies = list(operations[by_name[final0]].get("depends_on", []))
    ones_load_name = f"{name}_bias_epilogue_load_ones"
    ones_load: dict[str, Any] = {
        "name": ones_load_name,
        "engine": "dma",
        "opcode": "COPY_1D",
        "fields": {
            "common": {
                "src0": ones_ddr_name,
                "dst": ones_l1_name,
            },
            "dma": {"shape": [16], "count": 16},
        },
    }
    if original_dependencies:
        ones_load["depends_on"] = original_dependencies
    operations.insert(by_name[final0], ones_load)
    for item in operations:
        if item.get("name") == final0:
            item["depends_on"] = [ones_load_name]
            break

    rewritten: list[dict[str, Any]] = []
    replaced = 0
    for operation in operations:
        operation_name = str(operation.get("name", ""))
        tile = replaced
        if operation_name != f"{name}_dma_output_{tile}":
            rewritten.append(operation)
            continue
        columns = min(16, n - tile * 16)
        final_name = f"{name}_final_{tile}"
        if not rewritten or not any(
            str(item.get("name")) == final_name for item in rewritten
        ):
            raise Mqr4BiasEpilogueError(f"missing {final_name}")
        bias_name = f"{name}_bias_epilogue_bias_ddr_{tile}"
        output_name = f"{name}_bias_epilogue_output_ddr_{tile}"
        tensors[bias_name] = _tensor(
            bias_ddr + tile * 16 * 4, "ddr", "int32", columns * 4
        )
        tensors[output_name] = _tensor(
            output_ddr + tile * 16 * 4, "ddr", "int32", columns * 4
        )
        widen_name = f"{name}_bias_epilogue_widen_{tile}"
        preload_name = f"{name}_bias_epilogue_preload_{tile}"
        mac_name = f"{name}_bias_epilogue_mac_{tile}"
        rewritten.extend([
            {
                "name": widen_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [final_name],
                "fields": {
                    "common": {
                        "src0": f"output_{tile}",
                        "dst": widened_name,
                    },
                    "dma": {"shape": [columns], "count": columns},
                },
            },
            {
                "name": preload_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [widen_name],
                "fields": {
                    "common": {
                        "src0": bias_name,
                        "dst": fp32_output_name,
                    },
                    "dma": {"shape": [columns], "count": columns},
                },
            },
            {
                "name": mac_name,
                "engine": "complex",
                "opcode": "FP32_MAC",
                "depends_on": [preload_name],
                "fields": {
                    "common": {
                        "src0": widened_name,
                        "src1": ones_l1_name,
                        "src2": "output_scale",
                        "dst": fp32_output_name,
                    },
                    "complex": {
                        "rows": 1,
                        "length": columns,
                        "valid_length": columns,
                        "src0_i32": True,
                        "src1_broadcast": "feature",
                    },
                },
            },
            {
                "name": f"{name}_dma_output_{tile}",
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [mac_name],
                "fields": {
                    "common": {
                        "src0": fp32_output_name,
                        "dst": output_name,
                    },
                    "dma": {"shape": [columns], "count": columns},
                },
            },
        ])
        replaced += 1
    if replaced != tiles:
        raise Mqr4BiasEpilogueError(
            f"replaced {replaced} output tiles, expected {tiles}"
        )

    result = dict(document)
    result["tensors"] = tensors
    result["operations"] = rewritten
    metadata = dict(document.get("metadata", {}))
    metadata["mqr4_bias_epilogue"] = {
        "contract": "int16-sign-extend.fp32-mac-row-scale-bias.v1",
        "matrix_descriptor_extended": False,
        "runtime_cpu_tensor_math": False,
        "output_dtype": "fp32",
        "bias_dtype": "fp32",
        "ones_fp32_bits": 0x3F800000,
        "tiles": tiles,
    }
    result["metadata"] = metadata
    return result


__all__ = [
    "Mqr4BiasEpilogueError",
    "add_mqr4_v2_bias_epilogue",
    "pack_mqr4_bias_epilogue_constants",
]
