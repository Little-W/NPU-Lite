"""Compose Qwen2.5 decoder Linears with the tile-local MQR4 v2 ABI.

This module is intentionally limited to the Matrix boundary.  It gives the
full-token and prompt producers one auditable source of DYNAMIC_A8 and MQR4
ACCUM/REDUCE/FINAL commands while the surrounding nonlinear graph is being
migrated to the FP32 Complex contract.  Every transfer is an explicit NPU DMA;
there is no host copy or MQR3 fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_w4a8_lowering import (
    MQR4_V2_DIRECT_SCRATCH_BYTES,
    build_mqr4_v2_tiled_document,
    mqr4_v2_l1_capacity,
)


CAPABILITY = "qwen25.mqr4_v3.dynamic_a8.compact_wide.tile_local.v1"
MATRIX_COMMAND_FIELD = 48
DYNAMIC_A8_COMMAND_FIELD = 50
MQR4_CONTINUE_COMMAND_FIELD = 54
MQR4_INLINE_COMMAND_FIELD = 55
L1_BYTES = 1 << 20
ALIGNMENT = 64
GADDR_WINDOW_BYTES = 1 << 24

# Separate 40-bit DDR regions keep the generated layout easy to relocate and
# make accidental aliasing visible in the manifest.
DDR_BASES = {
    "source": 0x0100_0000_00,
    "output": 0x0110_0000_00,
    "weight": 0x0200_0000_00,
    "profile": 0x0300_0000_00,
    "state": 0x0300_4000_00,
    "descriptor": 0x0320_0000_00,
    "wide": 0x0300_5000_00,
    "shift": 0x0300_D000_00,
}

# One scratch allocation serves one sequential Linear.  Its largest user is
# down_proj (K=4864); the largest summary array is gate/up (N=4864).
L1_LAYOUT = {
    "source": 0x10000,
    "codes": 0x14C00,
    "weight": 0x16000,
    "profile": 0x1F800,
    "state": 0x20B40,
    # All N columns remain resident between ACCUM and FINAL.  The largest
    # Qwen2.5 projection (N=4864) needs 38,912 bytes of wide state, 4,864
    # shift bytes and 9,728 summary bytes, still far below the 1 MiB L1.
    "wide": 0x20B80,
    "shift": 0x33B80,
    "summary": 0x34E80,
    "output": 0x37480,
    "output_scale": 0x374C0,
    # A second weight/profile bank lets DMA fill tile t+1 while the Matrix
    # engine consumes tile t.  The largest down-projection panel pair uses
    # less than 88 KiB and remains well inside the 1 MiB L1 contract.
    "weight_alt": 0x38000,
    "profile_alt": 0x41800,
}


class Qwen25Mqr4V2GraphError(ValueError):
    """The Qwen2.5 Linear list cannot satisfy the frozen MQR4 v2 ABI."""


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) & -ALIGNMENT


def _projection(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def linear_shape(record: Mapping[str, Any]) -> tuple[int, int]:
    """Return the fixed Qwen2.5-0.5B K/N geometry for a Linear record."""

    name = str(record.get("name", ""))
    n = record.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise Qwen25Mqr4V2GraphError(f"{name or 'Linear'} has invalid N")
    projection = _projection(name)
    if projection in {"q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj"}:
        k = 896
    elif projection == "down_proj":
        k = 4864
    elif name == "lm_head":
        k = 896
    else:
        raise Qwen25Mqr4V2GraphError(f"unsupported Qwen2.5 Linear {name!r}")
    return k, n


def _decoder_records(
    composition: Mapping[str, Any], layer_count: int,
) -> list[tuple[int, Mapping[str, Any]]]:
    if isinstance(layer_count, bool) or not isinstance(layer_count, int) or not 1 <= layer_count <= 24:
        raise Qwen25Mqr4V2GraphError("layer_count must be in 1..24")
    raw = composition.get("linears")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 169:
        raise Qwen25Mqr4V2GraphError("composition must contain 169 Qwen2.5 Linears")
    records: list[tuple[int, Mapping[str, Any]]] = []
    for index, item in enumerate(raw[: layer_count * 7]):
        if not isinstance(item, Mapping):
            raise Qwen25Mqr4V2GraphError(f"linears[{index}] must be an object")
        expected_layer = index // 7
        name = str(item.get("name", ""))
        if not name.startswith(f"model.layers.{expected_layer}."):
            raise Qwen25Mqr4V2GraphError(
                f"linears[{index}] is outside decoder layer {expected_layer}"
            )
        linear_shape(item)
        records.append((index, item))
    return records


def _namespace_fragment(
    fragment: Mapping[str, Any], prefix: str, previous: str | None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], str]:
    tensor_names = set(fragment["tensors"])
    operation_names = {str(item["name"]) for item in fragment["operations"]}

    def rename(value: Any) -> Any:
        if isinstance(value, str):
            if value in tensor_names or value in operation_names:
                return f"{prefix}.{value}"
            return value
        if isinstance(value, list):
            return [rename(item) for item in value]
        if isinstance(value, dict):
            return {key: rename(item) for key, item in value.items()}
        return value

    tensors = {
        f"{prefix}.{name}": dict(value)
        for name, value in fragment["tensors"].items()
    }
    operations = [rename(dict(item)) for item in fragment["operations"]]
    if not operations:
        raise Qwen25Mqr4V2GraphError("MQR4 v2 fragment is empty")
    # A complete decoder contains more than 170k staging commands.  Encoding
    # a separate event edge for every adjacent operation would exhaust the
    # architectural 255-event namespace.  This graph is deliberately a
    # single in-order stream: ordered is the hardware dependency, while the
    # operation sequence still exposes every DMA and Matrix phase to audits.
    for operation in operations:
        operation.pop("depends_on", None)
        flags = dict(operation.get("flags", {}))
        flags["ordered"] = True
        operation["flags"] = flags
    return tensors, operations, str(operations[-1]["name"])


def build_decoder_linear_document(
    composition: Mapping[str, Any], *, layer_count: int = 24,
) -> dict[str, Any]:
    """Build one or all decoder layers with explicit v2 tile staging."""

    records = _decoder_records(composition, layer_count)
    cursors = dict(DDR_BASES)
    tensors: dict[str, dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []
    layouts: list[dict[str, Any]] = []
    previous: str | None = None
    peak_l1 = 0
    static_cursor = 0
    current_weight_window = -1
    for index, record in records:
        name = str(record["name"])
        layer = index // 7
        k, n = linear_shape(record)
        groups = k // 128
        tiles = (n + 15) // 16
        capacity = mqr4_v2_l1_capacity(k, n)
        if not capacity["fits_one_mib"]:
            raise Qwen25Mqr4V2GraphError(f"{name} exceeds the 1 MiB L1 contract")
        profile_bytes = sum(
            64 + groups * min(16, n - tile * 16) * 8
            for tile in range(tiles)
        )
        sizes = {
            "source": k * 4,
            "output": n * 2,
            "weight": groups * tiles * 1024,
            "profile": profile_bytes,
            "state": 64,
            # Dynamic A8 plus first ACCUM, REDUCE and first FINAL.
            # One Dynamic-A8 descriptor and one ACCUM MQR4 template per
            # Linear.  REDUCE and tile-0 FINAL use MQR4_INLINE deltas.
            "descriptor": 2 * 256,
            "wide": n * 8,
            "shift": n,
        }
        static_bytes = _align(sizes["weight"]) + _align(sizes["profile"]) + 64
        window_offset = static_cursor % GADDR_WINDOW_BYTES
        if window_offset + static_bytes > GADDR_WINDOW_BYTES:
            static_cursor = _align(static_cursor + GADDR_WINDOW_BYTES - window_offset)
        weight_window = static_cursor // GADDR_WINDOW_BYTES
        if weight_window > 15:
            raise Qwen25Mqr4V2GraphError(
                "decoder static weight/profile image exceeds 16 GADDR windows"
            )
        cursors["weight"] = DDR_BASES["weight"] + static_cursor
        cursors["profile"] = cursors["weight"] + _align(sizes["weight"])
        cursors["state"] = cursors["profile"] + _align(sizes["profile"])
        addresses = {key: cursors[key] for key in cursors}
        static_cursor += static_bytes
        fragment = build_mqr4_v2_tiled_document(
            name=f"linear{index}", k=k, n=n,
            source_ddr=addresses["source"], weight_ddr=addresses["weight"],
            profile_ddr=addresses["profile"], state_ddr=addresses["state"],
            output_ddr=addresses["output"],
            descriptor_ddr=addresses["descriptor"],
            wide_spill_ddr=addresses["wide"],
            shift_spill_ddr=addresses["shift"],
            source_l1=L1_LAYOUT["source"], weight_l1=L1_LAYOUT["weight"],
            profile_l1=L1_LAYOUT["profile"], state_l1=L1_LAYOUT["state"],
            codes_l1=L1_LAYOUT["codes"], wide_l1=L1_LAYOUT["wide"],
            shifts_l1=L1_LAYOUT["shift"], summaries_l1=L1_LAYOUT["summary"],
            output_l1=L1_LAYOUT["output"],
            output_scale_l1=L1_LAYOUT["output_scale"],
            weight_l1_alt=L1_LAYOUT["weight_alt"],
            profile_l1_alt=L1_LAYOUT["profile_alt"],
        )
        window_base = DDR_BASES["weight"] + weight_window * GADDR_WINDOW_BYTES
        for tensor_name, tensor in fragment["tensors"].items():
            if tensor.get("space") != "ddr":
                continue
            address = int(tensor["addr"])
            if tensor_name.startswith(("weight_ddr_", "profile_ddr_", "state_ddr_")):
                tensor["base_select"] = "weight"
                tensor["addr"] = address - window_base
            elif tensor_name.startswith("source_ddr_"):
                tensor["base_select"] = "input"
                tensor["addr"] = address - DDR_BASES["source"]
            elif tensor_name.startswith("output_ddr_"):
                tensor["base_select"] = "output"
                tensor["addr"] = address - DDR_BASES["output"]
            elif tensor_name.startswith("wide_ddr_"):
                tensor["base_select"] = "work"
                tensor["addr"] = address - DDR_BASES["wide"]
            elif tensor_name.startswith("shifts_ddr_"):
                tensor["base_select"] = "work"
                tensor["addr"] = address - DDR_BASES["wide"]
            else:
                raise Qwen25Mqr4V2GraphError(
                    f"unclassified DDR tensor {tensor_name}"
                )
            if not 0 <= int(tensor["addr"]) < GADDR_WINDOW_BYTES:
                raise Qwen25Mqr4V2GraphError(
                    f"{name} {tensor_name} exceeds its 16 MiB GADDR window"
                )
        if weight_window != current_weight_window:
            fragment["operations"].insert(0, {
                "name": f"linear{index}_set_weight_window",
                "engine": "control", "opcode": "SET_WEIGHT_WINDOW",
                "fields": {"control": {"weight_window": weight_window}},
                "flags": {"ordered": True},
            })
            current_weight_window = weight_window
        prefix = f"mqr4v2.layer{index // 7}.{_projection(name)}"
        local_tensors, local_operations, previous = _namespace_fragment(
            fragment, prefix, previous
        )
        tensors.update(local_tensors)
        operations.extend(local_operations)
        layouts.append({
            "linear_index": index, "name": name, "k": k, "n": n,
            "groups": groups, "tiles": tiles, "ddr": addresses,
            "bytes": sizes, "weight_window": weight_window,
            "l1_peak_bytes": int(capacity["resident_total"]),
        })
        peak_l1 = max(peak_l1, int(capacity["resident_total"]))
        for key, size in sizes.items():
            cursors[key] = _align(cursors[key] + size)

    for command_id, operation in enumerate(operations):
        operation["command_id"] = command_id % 1024
    max_l1_end = max(
        L1_LAYOUT["source"] + 4864 * 4,
        L1_LAYOUT["codes"] + 4864,
        L1_LAYOUT["weight"] + 38 * 1024,
        L1_LAYOUT["profile"] + 64 + 38 * 16 * 8,
        L1_LAYOUT["state"] + 64,
        L1_LAYOUT["wide"] + 16 * 8,
        L1_LAYOUT["shift"] + 16,
        L1_LAYOUT["summary"] + ((4864 + 15) // 16) * 32,
        L1_LAYOUT["output"] + MQR4_V2_DIRECT_SCRATCH_BYTES,
        L1_LAYOUT["output_scale"] + 4,
        L1_LAYOUT["weight_alt"] + 38 * 1024,
        L1_LAYOUT["profile_alt"] + 64 + 38 * 16 * 8,
    )
    if max_l1_end > L1_BYTES:
        raise Qwen25Mqr4V2GraphError("fixed MQR4 v2 scratch exceeds 1 MiB L1")
    return {
        "schema_version": 1,
        "target": {
            "axi_addr_bits": 40,
            "compiler_managed_command_id_reuse": True,
            "relocatable_gaddr": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "diagnostic_contract": CAPABILITY,
            "diagnostic_only": True,
            "executable_with_full_token_graph": False,
            "real_weight_profile_binding": False,
            "nonlinear_l1_edges_bound": False,
            "descriptor_pointer_relocation_bound": False,
            "layer_count": layer_count,
            "linear_count": len(records),
            "matrix_descriptor_version": 2,
            "matrix_phases": ["accum", "reduce", "final"],
            "dynamic_a8_external_descriptor": True,
            "required_command_fields": [
                MATRIX_COMMAND_FIELD,
                DYNAMIC_A8_COMMAND_FIELD,
                MQR4_CONTINUE_COMMAND_FIELD,
                MQR4_INLINE_COMMAND_FIELD,
            ],
            "mqr3_fallback": False,
            "runtime_cpu_tensor_math": False,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "explicit_dma_only": True,
            "performance_baseline_only": True,
            "performance_target_validated": False,
            "required_performance_work": [
                "coalesce_descriptor_and_program_streams",
                "retain_tile_data_across_adjacent_phases",
                "read_each_weight_tile_once",
                "overlap_full_duplex_dma_with_matrix_execution",
            ],
            "l1_bytes": L1_BYTES,
            "max_l1_end": max_l1_end,
            "peak_linear_l1_bytes": peak_l1,
            "output_scratch_bytes": MQR4_V2_DIRECT_SCRATCH_BYTES,
            "layouts": layouts,
            "ddr_region_ends": cursors,
            "static_weight_profile_bytes": static_cursor,
            "weight_window_count": current_weight_window + 1,
        },
    }


def compile_decoder_linear_images(
    composition: Mapping[str, Any], *, layer_count: int = 24,
) -> tuple[dict[str, Any], bytes, bytes]:
    """Compile the graph and materialize its contiguous external descriptors."""

    document = build_decoder_linear_document(composition, layer_count=layer_count)
    compiled, commands = npu_assembler.compile_document(document)
    descriptor_operations = [item for item in compiled if item.descriptor]
    expected = DDR_BASES["descriptor"]
    descriptors = bytearray()
    for item in descriptor_operations:
        if item.descriptor_addr != expected or len(item.descriptor) != 256:
            raise Qwen25Mqr4V2GraphError(
                "external descriptor image is not contiguous in command order"
            )
        descriptors.extend(item.descriptor)
        expected += 256
    metadata = document["metadata"]
    metadata["command_count"] = len(compiled)
    metadata["descriptor_count"] = len(descriptor_operations)
    metadata["descriptor_ddr_base"] = DDR_BASES["descriptor"]
    metadata["descriptor_bytes"] = len(descriptors)
    metadata["command_field_counts"] = {
        str(MATRIX_COMMAND_FIELD): sum(item.opcode == MATRIX_COMMAND_FIELD for item in compiled),
        str(DYNAMIC_A8_COMMAND_FIELD): sum(item.opcode == DYNAMIC_A8_COMMAND_FIELD for item in compiled),
        str(MQR4_CONTINUE_COMMAND_FIELD): sum(
            item.opcode == MQR4_CONTINUE_COMMAND_FIELD for item in compiled
        ),
        str(MQR4_INLINE_COMMAND_FIELD): sum(
            item.opcode == MQR4_INLINE_COMMAND_FIELD for item in compiled
        ),
    }
    return document, commands, bytes(descriptors)


__all__ = [
    "CAPABILITY",
    "DYNAMIC_A8_COMMAND_FIELD",
    "L1_LAYOUT",
    "MATRIX_COMMAND_FIELD",
    "MQR4_CONTINUE_COMMAND_FIELD",
    "MQR4_INLINE_COMMAND_FIELD",
    "Qwen25Mqr4V2GraphError",
    "build_decoder_linear_document",
    "compile_decoder_linear_images",
    "linear_shape",
]
