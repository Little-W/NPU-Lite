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
    *,
    ones_count: int = 16,
    multiplicand: float = 1.0,
) -> tuple[bytes, bytes]:
    """Return FP32 bias and a repeated feature multiplicand vector.

    The package builder writes these byte strings directly into its static
    DDR image.  Converting the checkpoint values here keeps all scalar work
    at compile time and gives every output tile the same feature-broadcast
    multiplicand.
    """

    if len(bias) == 0:
        raise Mqr4BiasEpilogueError("bias must contain at least one value")
    if (
        isinstance(ones_count, bool)
        or not isinstance(ones_count, int)
        or not 1 <= ones_count <= 256
    ):
        raise Mqr4BiasEpilogueError("ones_count must be in 1..256")
    try:
        converted_multiplicand = float(multiplicand)
    except (TypeError, ValueError) as error:
        raise Mqr4BiasEpilogueError(
            "multiplicand must be a finite FP32 value"
        ) from error
    if not math.isfinite(converted_multiplicand):
        raise Mqr4BiasEpilogueError(
            "multiplicand must be a finite FP32 value"
        )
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
    try:
        one = struct.pack("<f", converted_multiplicand)
    except OverflowError as error:
        raise Mqr4BiasEpilogueError(
            "multiplicand is outside the FP32 finite range"
        ) from error
    ones_blob = one * ones_count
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
    widened_l1_alt: int | None = None,
    fp32_output_l1_alt: int | None = None,
    bias_present: bool = True,
    ones_preloaded: bool = False,
) -> dict[str, Any]:
    """Replace each INT16 tile store with a hardware FP32 bias epilogue.

    ``document`` must be the result of ``build_mqr4_v2_tiled_document`` for
    the same ``name``.  The input mapping is copied; callers may reuse the
    original INT16-only fragment.  Bias values and the 16-element FP32 ones
    vector are compiler-produced static tensors in DDR.  When both alternate
    addresses are supplied, FINAL, widening DMA, and FP32 MAC use two banks
    with explicit last-reader dependencies, exposing a three-engine wave to
    the scheduler without weakening buffer lifetime ordering.  A preloaded
    constant may only be selected when the caller also proves that its load
    completes before this fragment and that no intervening operation writes
    the shared L1 range.
    """

    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise Mqr4BiasEpilogueError("n must be a positive integer")
    if (widened_l1_alt is None) != (fp32_output_l1_alt is None):
        raise Mqr4BiasEpilogueError(
            "alternate widened/FP32 buffers must be configured together"
        )
    pipelined = widened_l1_alt is not None
    if not isinstance(bias_present, bool):
        raise Mqr4BiasEpilogueError("bias_present must be boolean")
    if not isinstance(ones_preloaded, bool):
        raise Mqr4BiasEpilogueError("ones_preloaded must be boolean")
    addresses = {
        "bias_ddr": bias_ddr,
        "ones_ddr": ones_ddr,
        "output_ddr": output_ddr,
        "widened_l1": widened_l1,
        "fp32_output_l1": fp32_output_l1,
        "ones_l1": ones_l1,
    }
    if pipelined:
        addresses["widened_l1_alt"] = int(widened_l1_alt)
        addresses["fp32_output_l1_alt"] = int(fp32_output_l1_alt)
    for label, address in addresses.items():
        if not isinstance(address, int) or isinstance(address, bool) or address < 0:
            raise Mqr4BiasEpilogueError(f"{label} must be a non-negative integer")
        if address & 0x3f:
            raise Mqr4BiasEpilogueError(f"{label} must be 64-byte aligned")
    if pipelined and (
        int(widened_l1_alt) == widened_l1
        or int(fp32_output_l1_alt) == fp32_output_l1
    ):
        raise Mqr4BiasEpilogueError(
            "alternate epilogue buffers must have distinct addresses"
        )

    tensors = {
        str(key): dict(value)
        for key, value in dict(document.get("tensors", {})).items()
    }
    operations = [dict(item) for item in document.get("operations", [])]
    if not tensors or not operations:
        raise Mqr4BiasEpilogueError("MQR4 document must contain tensors and operations")
    tiles = (n + 15) // 16
    if pipelined and tiles > 1 and (
        int(tensors.get("output_0", {}).get("addr", -1)) ==
        int(tensors.get("output_1", {}).get("addr", -1))
    ):
        raise Mqr4BiasEpilogueError(
            "double-buffered epilogue requires distinct Matrix output buffers"
        )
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
    if not ones_preloaded:
        tensors[ones_ddr_name] = _tensor(ones_ddr, "ddr", "int32", 64)
    tensors[ones_l1_name] = _tensor(ones_l1, "l1", "int32", 64)
    tensors[widened_name] = _tensor(widened_l1, "l1", "int32", 64)
    tensors[fp32_output_name] = _tensor(
        fp32_output_l1, "l1", "int32", 64
    )
    widened_alt_name = f"{name}_bias_epilogue_widened_alt"
    fp32_output_alt_name = f"{name}_bias_epilogue_fp32_output_alt"
    if pipelined:
        tensors[widened_alt_name] = _tensor(
            int(widened_l1_alt), "l1", "int32", 64
        )
        tensors[fp32_output_alt_name] = _tensor(
            int(fp32_output_l1_alt), "l1", "int32", 64
        )
        if any("_reload_" in str(item.get("name", "")) for item in operations):
            raise Mqr4BiasEpilogueError(
                "double-buffered epilogue requires resident MQR4 wide state"
            )

    by_name = {str(item.get("name")): index for index, item in enumerate(operations)}
    final0 = f"{name}_final_0"
    if final0 not in by_name:
        raise Mqr4BiasEpilogueError(f"missing {final0}")
    final_operation = operations[by_name[final0]]
    original_dependencies = list(final_operation.get("depends_on", []))
    ones_load_name = f"{name}_bias_epilogue_load_ones"
    constant_loads: list[dict[str, Any]] = []
    if not ones_preloaded:
        constant_loads.append({
            "name": ones_load_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "fields": {
                "common": {"src0": ones_ddr_name, "dst": ones_l1_name},
                "dma": {"shape": [16], "count": 16},
            },
        })
    if constant_loads:
        for index, load in enumerate(constant_loads):
            dependencies = (
                original_dependencies if index == 0
                else [str(constant_loads[index - 1]["name"])]
            )
            if dependencies:
                load["depends_on"] = dependencies
        operations[by_name[final0]:by_name[final0]] = constant_loads
        final_operation["depends_on"] = [str(constant_loads[-1]["name"])]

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
        if bias_present:
            tensors[bias_name] = _tensor(
                bias_ddr + tile * 16 * 4, "ddr", "int32", columns * 4
            )
        tensors[output_name] = _tensor(
            output_ddr + tile * 16 * 4, "ddr", "int32", columns * 4
        )
        widen_name = f"{name}_bias_epilogue_widen_{tile}"
        preload_name = f"{name}_bias_epilogue_preload_{tile}"
        mac_name = f"{name}_bias_epilogue_mac_{tile}"
        tile_widened_name = (
            widened_alt_name if pipelined and tile & 1 else widened_name
        )
        tile_fp32_output_name = (
            fp32_output_alt_name if pipelined and tile & 1
            else fp32_output_name
        )
        widen_dependencies = [final_name]
        preload_dependencies = [widen_name]
        if pipelined and tile >= 2:
            # A two-tile distance reuses the same output, widened, and FP32
            # banks.  Wait only for the last reader of each bank; Matrix,
            # DMA, and Complex may otherwise execute the wave concurrently.
            widen_dependencies.append(
                f"{name}_bias_epilogue_mac_{tile - 2}"
            )
            preload_dependencies.append(f"{name}_dma_output_{tile - 2}")
        rewritten.append({
                "name": widen_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": widen_dependencies,
                "fields": {
                    "common": {
                        "src0": f"output_{tile}",
                        "dst": tile_widened_name,
                    },
                    "dma": {"shape": [columns], "count": columns},
                },
            })
        if bias_present:
            rewritten.append({
                "name": preload_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": preload_dependencies,
                "fields": {
                    "common": {
                        "src0": bias_name,
                        "dst": tile_fp32_output_name,
                    },
                    "dma": {"shape": [columns], "count": columns},
                },
            })
        rewritten.extend([
            {
                "name": mac_name,
                "engine": "complex",
                "opcode": "FP32_MAC" if bias_present else "FP32_MUL_SCALE",
                "depends_on": [preload_name if bias_present else widen_name],
                "fields": {
                    "common": {
                        "src0": tile_widened_name,
                        "src1": ones_l1_name,
                        "src2": "output_scale",
                        "dst": tile_fp32_output_name,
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
                        "src0": tile_fp32_output_name,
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

    by_rewritten_name = {
        str(item.get("name")): item for item in rewritten
    }
    for tile in range(1, tiles):
        final = by_rewritten_name[f"{name}_final_{tile}"]
        if pipelined:
            dependencies = [f"{name}_final_{tile - 1}"]
            if tile >= 2:
                dependencies.append(
                    f"{name}_bias_epilogue_widen_{tile - 2}"
                )
        else:
            # The INT16 destinations may be disjoint, but widening/MAC still
            # reuse one scratch bank. Preserve its last-reader dependency.
            dependencies = [f"{name}_dma_output_{tile - 1}"]
        final["depends_on"] = dependencies

    result = dict(document)
    result["tensors"] = tensors
    result["operations"] = rewritten
    metadata = dict(document.get("metadata", {}))
    metadata["mqr4_bias_epilogue"] = {
        "contract": "int16-sign-extend.fp32-mac-row-scale-bias.v2",
        "matrix_descriptor_extended": False,
        "runtime_cpu_tensor_math": False,
        "output_dtype": "fp32",
        "bias_dtype": "fp32",
        "bias_present": bias_present,
        "zero_source": "implicit-complex-operand" if not bias_present else None,
        "ones_preloaded": ones_preloaded,
        "ones_fp32_bits": 0x3F800000,
        "tiles": tiles,
        "double_buffered": pipelined,
    }
    result["metadata"] = metadata
    return result


def add_mqr4_v2_batched_bias_epilogue(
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
    bias_present: bool = True,
    ones_preloaded: bool = False,
    batch_columns: int = 256,
) -> dict[str, Any]:
    """Fuse contiguous FINAL tiles into wide DMA/Complex epilogue batches.

    Matrix still emits one 16-column FINAL command because that is its frozen
    descriptor contract.  The FINAL destinations must, however, be contiguous
    in L1 (use ``final_output_l1`` in
    :func:`build_mqr4_v2_tiled_document`).  One numeric DMA widening and one
    Complex FP32 scale command then consume up to 256 columns.  This removes
    the per-tile setup bottleneck while retaining command-level overlap between
    the following Matrix FINAL batch and the current DMA/Complex batch.
    """

    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise Mqr4BiasEpilogueError("n must be a positive integer")
    if (
        isinstance(batch_columns, bool)
        or not isinstance(batch_columns, int)
        or not 1 <= batch_columns <= 256
        or batch_columns % 16
    ):
        raise Mqr4BiasEpilogueError(
            "batch_columns must be a multiple of 16 in 16..256"
        )
    if not isinstance(bias_present, bool) or not isinstance(ones_preloaded, bool):
        raise Mqr4BiasEpilogueError(
            "bias_present and ones_preloaded must be boolean"
        )
    addresses = {
        "bias_ddr": bias_ddr,
        "ones_ddr": ones_ddr,
        "output_ddr": output_ddr,
        "widened_l1": widened_l1,
        "fp32_output_l1": fp32_output_l1,
        "ones_l1": ones_l1,
    }
    for label, address in addresses.items():
        if (
            isinstance(address, bool)
            or not isinstance(address, int)
            or address < 0
            or address & 0x3f
        ):
            raise Mqr4BiasEpilogueError(
                f"{label} must be a non-negative 64-byte-aligned integer"
            )
    for label, address, size in (
        ("widened_l1", widened_l1, n * 4),
        ("fp32_output_l1", fp32_output_l1, n * 4),
        ("ones_l1", ones_l1, min(batch_columns, n) * 4),
    ):
        if address + size > 1 << 20:
            raise Mqr4BiasEpilogueError(f"{label} exceeds 1 MiB L1")

    tensors = {
        str(key): dict(value)
        for key, value in dict(document.get("tensors", {})).items()
    }
    operations = [dict(item) for item in document.get("operations", [])]
    if not tensors or not operations:
        raise Mqr4BiasEpilogueError(
            "MQR4 document must contain tensors and operations"
        )
    if any("_reload_" in str(item.get("name", "")) for item in operations):
        raise Mqr4BiasEpilogueError(
            "batched epilogue requires resident MQR4 wide state"
        )
    tiles = (n + 15) // 16
    for tile in range(tiles):
        final = tensors.get(f"final_output_{tile}")
        columns = min(16, n - tile * 16)
        expected = (
            int(tensors["final_output_0"]["addr"]) + tile * 16 * 2
            if "final_output_0" in tensors else -1
        )
        if (
            final is None
            or final.get("space") != "l1"
            or final.get("dtype") != "int16"
            or int(final.get("addr", -1)) != expected
            or int(final.get("region_bytes", -1)) != columns * 2
        ):
            raise Mqr4BiasEpilogueError(
                "batched epilogue requires contiguous final_output_<tile> tensors"
            )

    output_scale = tensors.get("output_scale")
    if (
        output_scale is None
        or output_scale.get("space") != "l1"
        or int(output_scale.get("addr", -1)) & 0xf
    ):
        raise Mqr4BiasEpilogueError(
            "output_scale must be a 16-byte-aligned L1 tensor"
        )
    output_scale["region_bytes"] = max(
        16, int(output_scale.get("region_bytes", 0))
    )

    # ``src1_broadcast=feature`` broadcasts one source row across output rows;
    # elements within that row still advance with the feature index.  Keep a
    # full batch of binary32 1.0 values so every SIMD lane multiplies by one.
    ones_elements = batch_columns
    ones_ddr_name = f"{name}_bias_epilogue_ones_ddr"
    ones_l1_name = f"{name}_bias_epilogue_ones_l1"
    if not ones_preloaded:
        tensors[ones_ddr_name] = _tensor(
            ones_ddr, "ddr", "int32", ones_elements * 4
        )
    tensors[ones_l1_name] = _tensor(
        ones_l1, "l1", "int32", ones_elements * 4
    )
    tensors[f"{name}_bias_epilogue_widened"] = _tensor(
        widened_l1, "l1", "int32", n * 4
    )
    tensors[f"{name}_bias_epilogue_fp32_output"] = _tensor(
        fp32_output_l1, "l1", "int32", n * 4
    )

    final0_name = f"{name}_final_0"
    final0_index = next(
        (index for index, item in enumerate(operations)
         if item.get("name") == final0_name),
        None,
    )
    if final0_index is None:
        raise Mqr4BiasEpilogueError(f"missing {final0_name}")
    ones_load_name = f"{name}_bias_epilogue_load_ones"
    prefix = operations[:final0_index]
    final_stream = operations[final0_index:]
    if not ones_preloaded:
        load: dict[str, Any] = {
            "name": ones_load_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "fields": {
                "common": {"src0": ones_ddr_name, "dst": ones_l1_name},
                "dma": {"shape": [ones_elements], "count": ones_elements},
            },
        }
        # The multiplicand is a compile-time constant in a dedicated L1
        # scratch range.  Waiting for Matrix REDUCE here made this DMA a
        # serial bubble between FINAL and the Complex MAC.  Leave the load
        # independent so the DMA engine can fill it while Matrix finishes;
        # every MAC below still waits for this producer event.
        prefix.append(load)

    rewritten = list(prefix)
    output_stores = {
        f"{name}_dma_output_{tile}" for tile in range(tiles)
    }
    finals_seen = 0
    batches = 0
    for operation in final_stream:
        operation_name = str(operation.get("name", ""))
        if operation_name in output_stores:
            continue
        expected_final = f"{name}_final_{finals_seen}"
        if operation_name != expected_final:
            rewritten.append(operation)
            continue

        tile = finals_seen
        operation = dict(operation)
        dependencies = [
            str(item) for item in operation.get("depends_on", [])
            if str(item) not in output_stores
        ]
        if tile and f"{name}_final_{tile - 1}" not in dependencies:
            dependencies.append(f"{name}_final_{tile - 1}")
        if dependencies:
            operation["depends_on"] = dependencies
        else:
            operation.pop("depends_on", None)
        rewritten.append(operation)
        finals_seen += 1

        column_stop = min(n, (tile + 1) * 16)
        if column_stop != n and column_stop % batch_columns:
            continue
        column_start = (column_stop - 1) // batch_columns * batch_columns
        columns = column_stop - column_start
        batch = batches
        batches += 1
        input_name = f"{name}_bias_epilogue_final_batch_{batch}"
        widened_name = f"{name}_bias_epilogue_widened_batch_{batch}"
        fp32_name = f"{name}_bias_epilogue_fp32_batch_{batch}"
        output_name = f"{name}_bias_epilogue_output_ddr_batch_{batch}"
        tensors[input_name] = _tensor(
            int(tensors["final_output_0"]["addr"]) + column_start * 2,
            "l1", "int16", columns * 2,
        )
        tensors[widened_name] = _tensor(
            widened_l1 + column_start * 4, "l1", "int32", columns * 4
        )
        tensors[fp32_name] = _tensor(
            fp32_output_l1 + column_start * 4,
            "l1", "int32", columns * 4,
        )
        tensors[output_name] = _tensor(
            output_ddr + column_start * 4, "ddr", "int32", columns * 4
        )
        bias_name = f"{name}_bias_epilogue_bias_ddr_batch_{batch}"
        if bias_present:
            tensors[bias_name] = _tensor(
                bias_ddr + column_start * 4,
                "ddr", "int32", columns * 4,
            )

        widen_name = f"{name}_bias_epilogue_widen_batch_{batch}"
        preload_name = f"{name}_bias_epilogue_preload_batch_{batch}"
        mac_name = f"{name}_bias_epilogue_mac_batch_{batch}"
        rewritten.append({
            "name": widen_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "depends_on": [operation_name],
            "fields": {
                "common": {"src0": input_name, "dst": widened_name},
                "dma": {"shape": [columns], "count": columns},
            },
        })
        if bias_present:
            rewritten.append({
                "name": preload_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [widen_name],
                "fields": {
                    "common": {"src0": bias_name, "dst": fp32_name},
                    "dma": {"shape": [columns], "count": columns},
                },
            })
        mac_dependencies = [preload_name if bias_present else widen_name]
        if batch:
            # A shared multiplicand/scale cannot be released by the last
            # named MAC unless every earlier MAC is its explicit ancestor.
            mac_dependencies.append(f"{name}_bias_epilogue_mac_batch_{batch - 1}")
        elif not ones_preloaded:
            mac_dependencies.append(ones_load_name)
        rewritten.append({
            "name": mac_name,
            "engine": "complex",
            "opcode": "FP32_MAC" if bias_present else "FP32_MUL_SCALE",
            "depends_on": mac_dependencies,
            "fields": {
                "common": {
                    "src0": widened_name,
                    "src1": ones_l1_name,
                    "src2": "output_scale",
                    "dst": fp32_name,
                },
                "complex": {
                    "rows": 1,
                    "length": columns,
                    "valid_length": columns,
                    "src0_i32": True,
                    "src1_broadcast": "feature",
                },
            },
        })
        rewritten.append({
            "name": f"{name}_dma_output_batch_{batch}",
            "engine": "dma",
            "opcode": "COPY_1D",
            "depends_on": [mac_name] + ([f"{name}_dma_output_batch_{batch - 1}"] if batch else []),
            "fields": {
                "common": {"src0": fp32_name, "dst": output_name},
                "dma": {"shape": [columns], "count": columns},
            },
        })

    if finals_seen != tiles:
        raise Mqr4BiasEpilogueError(
            f"found {finals_seen} FINAL tiles, expected {tiles}"
        )
    expected_batches = (n + batch_columns - 1) // batch_columns
    if batches != expected_batches:
        raise Mqr4BiasEpilogueError(
            f"created {batches} batches, expected {expected_batches}"
        )

    result = dict(document)
    result["tensors"] = tensors
    result["operations"] = rewritten
    metadata = dict(document.get("metadata", {}))
    metadata["mqr4_bias_epilogue"] = {
        "contract": "int16-contiguous.fp32-mac-row-scale-bias.batch256.v3",
        "matrix_descriptor_extended": False,
        "runtime_cpu_tensor_math": False,
        "output_dtype": "fp32",
        "bias_dtype": "fp32",
        "bias_present": bias_present,
        "ones_preloaded": ones_preloaded,
        "ones_fp32_bits": 0x3F800000,
        "tiles": tiles,
        "batches": batches,
        "batch_columns": batch_columns,
        "matrix_complex_overlap": True,
    }
    result["metadata"] = metadata
    return result


__all__ = [
    "Mqr4BiasEpilogueError",
    "add_mqr4_v2_bias_epilogue",
    "add_mqr4_v2_batched_bias_epilogue",
    "pack_mqr4_bias_epilogue_constants",
]
