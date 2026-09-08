#!/usr/bin/env python3
"""Build a reproducible LFM2.5 decode budget from a GGUF tensor table.

The output separates static model facts, cycles measured for the current RTL
under its no-stall two-cycle L1 test model, and assumptions for future
hardware. It must not be presented as an end-to-end token measurement.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from . import lfm2_gguf
except ImportError:
    import lfm2_gguf  # type: ignore[no-redef]


CLOCK_HZ = 100_000_000
DDR_BYTES_PER_CYCLE = 8
TARGET_CYCLES_PER_TOKEN = 50_000_000
TARGET_TAIL_CYCLES = {2_048: 2_000_000, 4_096: 2_400_000}

# Proposed INT8 KV ABI: six Attention layers, eight KV heads, head width 64,
# and one K plus one V byte for every context position.
KV_BYTES_PER_CONTEXT_TOKEN = 6_144
KV_APPEND_BYTES = 6_144
ATTENTION_MAC_PER_CONTEXT_TOKEN = 12_288
INT8_ARRAY_MAC_PER_CYCLE = 64

SHORTCONV_LAYERS = 10
SHORTCONV_HIDDEN = 1_024
SHORTCONV_KERNEL = 3

# Local RTL measurements retained to explain the arithmetic lower bound.
RTL_SHARED_VECTOR_MUL_1024_CYCLES = 4_612
RTL_REDUCE_3X256_CYCLES = 1_583

# A TVM-generated 1,024-channel ShortConv core run in the cycle CModel.  The
# package contains both gate multiplies, the three-row L1 state update, four
# FP32_REDUCE_MAC tiles, FP32-to-INT8 conversion, final requantization, and
# conservative standalone input/constant/output DMA.
GENERATED_SHORTCONV_CORE_COMMANDS_PER_LAYER = 93
GENERATED_SHORTCONV_CORE_CMODEL_CYCLES_PER_LAYER = 20_454

# The tied token embedding occupies four native Q6_K blocks for one lookup.
EMBEDDING_GATHER_BYTES = 840

# Current Direct no-stall results from tb_npu_matrix_direct_array_engine.
# They use the two-cycle L1 response model and include A fill, Matrix issue,
# partial writes, pipeline drain, and the task boundary.
RTL_MATRIX_CYCLES = {
    ("q4", 4096): 2_821,
    ("q4", 1024): 709,
    ("q4", 512): 357,
    ("q6", 1024): 1_413,
}

# Current FP32_REDUCE_MAC results from tb_npu_complex_fp32_mac_stream.
# Every model command has 16 output lanes; only its row count varies.
RTL_REDUCE_CYCLES = {16: 754, 32: 1_506}

# Current regular INT8 Direct measurements used for QK/PV projections.
RTL_ATTENTION_MATRIX_CYCLES = {64: 32, 2_048: 528, 4_096: 1_040}


@dataclass
class LinearClassBudget:
    tensors: int = 0
    mac: int = 0
    direct_bytes: int = 0
    native_bytes: int = 0
    matrix_commands: int = 0
    matrix_groups: int = 0
    matrix_cycles_current: int = 0
    matrix_cycles_reuse_a: int = 0
    a_fill_tasks: int = 0
    a_reuse_tasks: int = 0
    a_fill_beats: int = 0
    a_current_beats: int = 0
    partial_rows: int = 0
    reduce_commands: int = 0
    reduce_elements: int = 0
    reduce_cycles_current: int = 0


def _linear_class(name: str) -> str | None:
    if name == "token_embd.weight":
        return "lm_head"
    if ".ffn_gate." in name or ".ffn_up." in name:
        return "ffn_gate_up"
    if ".ffn_down." in name:
        return "ffn_down"
    if ".shortconv.in_proj." in name:
        return "shortconv_in"
    if ".shortconv.out_proj." in name:
        return "shortconv_out"
    if ".attn_q.weight" in name or ".attn_output.weight" in name:
        return "attention_q_output"
    if ".attn_k.weight" in name or ".attn_v.weight" in name:
        return "attention_k_v"
    return None


def _expanded_direct_bytes(tensor: lfm2_gguf.GGUFTensor) -> int:
    if len(tensor.dimensions) != 2:
        raise ValueError(f"linear tensor {tensor.name} is not rank two")
    k, n = tensor.dimensions
    n_tiles = (n + 15) // 16
    if tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q4_0:
        return n_tiles * ((k // 8) * 64 + (k // 32) * 64)
    if tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q6_K:
        return n_tiles * ((k // 4) * 64 + (k // 16) * 64)
    raise ValueError(f"linear tensor {tensor.name} has unsupported type")


def _add_linear_tensor(
    budget: LinearClassBudget,
    tensor: lfm2_gguf.GGUFTensor,
) -> None:
    k, n = tensor.dimensions
    if tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q4_0:
        kind = "q4"
        group_k = 8
        plan = lfm2_gguf.plan_native_q4_w4a8_linear(k, n)
    elif tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q6_K:
        kind = "q6"
        group_k = 4
        plan = lfm2_gguf.plan_native_q6_w6a8_linear(k, n)
    else:
        raise ValueError(f"linear tensor {tensor.name} has unsupported type")

    budget.tensors += 1
    budget.mac += tensor.element_count
    budget.direct_bytes += _expanded_direct_bytes(tensor)
    budget.native_bytes += tensor.byte_count
    loaded_segments: set[tuple[int, int]] = set()

    for segment in plan:
        groups = segment.k_length // group_k
        if kind == "q4":
            partial_rows = segment.partial_block_count
            batches = lfm2_gguf.plan_native_q4_reduction_batches(segment)
        else:
            partial_rows = segment.partial_group_count
            batches = lfm2_gguf.plan_native_q6_reduction_batches(segment)

        key = (kind, segment.k_length)
        if key not in RTL_MATRIX_CYCLES:
            raise ValueError(f"missing RTL Matrix measurement for {key}")
        current_cycles = RTL_MATRIX_CYCLES[key]
        segment_key = (segment.k_start, segment.k_length)
        first_consumer = segment_key not in loaded_segments
        if first_consumer:
            loaded_segments.add(segment_key)
            reuse_cycles = current_cycles
            budget.a_fill_tasks += 1
            budget.a_fill_beats += groups
        else:
            # The current controller spends G+2 cycles filling the root RAM.
            reuse_cycles = current_cycles - groups - 2
            budget.a_reuse_tasks += 1

        budget.matrix_commands += 1
        budget.matrix_groups += groups
        budget.matrix_cycles_current += current_cycles
        budget.matrix_cycles_reuse_a += reuse_cycles
        budget.a_current_beats += groups
        budget.partial_rows += partial_rows
        budget.reduce_commands += len(batches)
        budget.reduce_elements += partial_rows * segment.n_length
        for batch in batches:
            if segment.n_length != 16:
                raise ValueError(
                    "the checked model unexpectedly has a partial N tile"
                )
            if batch.rows not in RTL_REDUCE_CYCLES:
                raise ValueError(
                    f"missing RTL reduction measurement for {batch.rows} rows"
                )
            budget.reduce_cycles_current += RTL_REDUCE_CYCLES[batch.rows]


def _sum_budgets(values: list[LinearClassBudget]) -> LinearClassBudget:
    result = LinearClassBudget()
    for value in values:
        for field in result.__dataclass_fields__:
            setattr(result, field, getattr(result, field) + getattr(value, field))
    return result


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _cycles_at_efficiency(byte_count: int, efficiency_percent: int) -> int:
    return _ceil_div(
        byte_count * 100,
        DDR_BYTES_PER_CYCLE * efficiency_percent,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _attention_budget(context: int) -> dict[str, int]:
    # Existing M=1 mapping: per layer QK uses one K=64 command per query head
    # and 16-column context tile; PV uses four 16-column commands per head.
    qk_commands = 6 * 16 * _ceil_div(context, 16)
    pv_commands = 6 * 16 * 4
    qk_cycles = qk_commands * RTL_ATTENTION_MATRIX_CYCLES[64]
    if context not in RTL_ATTENTION_MATRIX_CYCLES:
        raise ValueError(
            "current RTL attention cycles are measured only for context "
            "2048 and 4096"
        )
    pv_cycles = pv_commands * RTL_ATTENTION_MATRIX_CYCLES[context]
    return {
        "mac": ATTENTION_MAC_PER_CONTEXT_TOKEN * context,
        "ideal_issue_cycles": _ceil_div(
            ATTENTION_MAC_PER_CONTEXT_TOKEN * context,
            INT8_ARRAY_MAC_PER_CYCLE,
        ),
        "qk_commands": qk_commands,
        "pv_commands": pv_commands,
        "current_no_stall_cycles": qk_cycles + pv_cycles,
        "kv_read_bytes_int8": KV_BYTES_PER_CONTEXT_TOKEN * context,
        "kv_append_bytes_int8": KV_APPEND_BYTES,
    }


def build_budget(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    model = lfm2_gguf.read_gguf(source)
    classes: dict[str, LinearClassBudget] = {}
    layers = {
        layer: LinearClassBudget()
        for layer in range(int(model.metadata["lfm2.block_count"]))
    }
    layer_f32_bytes = {layer: 0 for layer in layers}
    layer_kinds: dict[int, str] = {}
    f32_bytes = 0
    f32_elements = 0

    for tensor in model.tensors:
        layer: int | None = None
        if tensor.name.startswith("blk."):
            layer = int(tensor.name.split(".", 2)[1])
            if ".shortconv." in tensor.name:
                layer_kinds[layer] = "shortconv"
            elif ".attn_q." in tensor.name:
                layer_kinds[layer] = "attention"
        if tensor.ggml_type == lfm2_gguf.GGML_TYPE_F32:
            f32_bytes += tensor.byte_count
            f32_elements += tensor.element_count
            if layer is not None:
                layer_f32_bytes[layer] += tensor.byte_count
            continue
        category = _linear_class(tensor.name)
        if category is None:
            raise ValueError(f"unclassified quantized tensor {tensor.name}")
        budget = classes.setdefault(category, LinearClassBudget())
        _add_linear_tensor(budget, tensor)
        if layer is not None:
            _add_linear_tensor(layers[layer], tensor)

    total = _sum_budgets(list(classes.values()))
    direct_fixed_bytes = total.direct_bytes + f32_bytes
    native_fixed_bytes = sum(tensor.byte_count for tensor in model.tensors)
    if direct_fixed_bytes != 263_715_840:
        raise ValueError(
            f"unexpected expanded payload {direct_fixed_bytes}; model changed"
        )
    if native_fixed_bytes != 216_923_136:
        raise ValueError(
            f"unexpected native payload {native_fixed_bytes}; model changed"
        )

    # Two DMA commands per linear Matrix command are the minimum for B/code
    # and scale input. This excludes every non-linear and Attention command.
    linear_program_commands_min = (
        total.matrix_commands * 3 + total.reduce_commands
    )
    linear_program_bytes_min = linear_program_commands_min * 16

    contexts: dict[str, Any] = {}
    lm_head = classes["lm_head"]
    lm_head_native_ddr_cycles_at_80pct = _cycles_at_efficiency(
        lm_head.native_bytes, 80
    )
    lm_head_reduce_cycles_at_40pct = _ceil_div(
        lm_head.reduce_elements * 5, 2
    )
    lm_head_40pct_dependency_penalty = max(
        0,
        lm_head_reduce_cycles_at_40pct
        - lm_head_native_ddr_cycles_at_80pct,
    )
    for context in (2_048, 4_096):
        attention = _attention_budget(context)
        direct_system_bytes_min = (
            direct_fixed_bytes
            + EMBEDDING_GATHER_BYTES
            + attention["kv_read_bytes_int8"]
            + attention["kv_append_bytes_int8"]
            + linear_program_bytes_min
        )
        native_system_bytes_min = (
            native_fixed_bytes
            + EMBEDDING_GATHER_BYTES
            + attention["kv_read_bytes_int8"]
            + attention["kv_append_bytes_int8"]
            + linear_program_bytes_min
        )
        direct_ddr_cycles_at_80pct = _cycles_at_efficiency(
            direct_system_bytes_min, 80
        )
        native_ddr_cycles_at_80pct = _cycles_at_efficiency(
            native_system_bytes_min, 80
        )
        tail_cycles = TARGET_TAIL_CYCLES[context]
        contexts[str(context)] = {
            "attention": attention,
            "direct_system_bytes_min": direct_system_bytes_min,
            "direct_ddr_cycles_line_rate": _cycles_at_efficiency(
                direct_system_bytes_min, 100
            ),
            "direct_ddr_cycles_at_80pct": direct_ddr_cycles_at_80pct,
            "native_system_bytes_min": native_system_bytes_min,
            "native_ddr_cycles_line_rate": _cycles_at_efficiency(
                native_system_bytes_min, 100
            ),
            "native_ddr_cycles_at_80pct": native_ddr_cycles_at_80pct,
            "design_projection": {
                "tail_cycles": tail_cycles,
                "direct_reduce_0p5_cycles": (
                    direct_ddr_cycles_at_80pct + tail_cycles
                ),
                "native_reduce_0p5_cycles": (
                    native_ddr_cycles_at_80pct + tail_cycles
                ),
                "native_reduce_0p4_cycles": (
                    native_ddr_cycles_at_80pct
                    + lm_head_40pct_dependency_penalty
                    + tail_cycles
                ),
                "lm_head_0p4_dependency_penalty": (
                    lm_head_40pct_dependency_penalty
                ),
            },
        }

    layer_records: dict[str, Any] = {}
    for layer, budget in layers.items():
        record = asdict(budget)
        record.update(
            {
                "kind": layer_kinds[layer],
                "f32_parameter_bytes": layer_f32_bytes[layer],
                "direct_fixed_bytes": (
                    budget.direct_bytes + layer_f32_bytes[layer]
                ),
                "native_fixed_bytes": (
                    budget.native_bytes + layer_f32_bytes[layer]
                ),
                "linear_program_commands_min": (
                    budget.matrix_commands * 3 + budget.reduce_commands
                ),
            }
        )
        layer_records[str(layer)] = record

    shortconv_gate_mul = SHORTCONV_LAYERS * SHORTCONV_HIDDEN * 2
    shortconv_depthwise_mac = (
        SHORTCONV_LAYERS * SHORTCONV_HIDDEN * SHORTCONV_KERNEL
    )
    shortconv_known_cycles_per_layer = (
        RTL_SHARED_VECTOR_MUL_1024_CYCLES * 2
        + RTL_REDUCE_3X256_CYCLES * 4
    )

    return {
        "classification": {
            "model_tensor_and_planner_values": "static_exact",
            "matrix_and_reduce_cycles": "rtl_no_stall_measured",
            "ddr_80pct": "design_assumption",
            "complete_token_cycles": "design_projection_not_measured",
        },
        "model": {
            "path": str(source),
            "sha256": _sha256(source),
            "name": model.metadata.get("general.name"),
            "layers": model.metadata.get("lfm2.block_count"),
            "hidden": model.metadata.get("lfm2.embedding_length"),
            "ffn": model.metadata.get("lfm2.feed_forward_length"),
            "tensor_count": len(model.tensors),
            "file_bytes": source.stat().st_size,
            "native_tensor_bytes": native_fixed_bytes,
        },
        "linear_classes": {
            key: asdict(value) for key, value in sorted(classes.items())
        },
        "layers": layer_records,
        "linear_total": asdict(total),
        "shortconv": {
            "mapping_status": (
                "core_emitted_cmodel_verified_model_integration_pending"
            ),
            "layers": SHORTCONV_LAYERS,
            "hidden": SHORTCONV_HIDDEN,
            "kernel": SHORTCONV_KERNEL,
            "gate_multiplications": shortconv_gate_mul,
            "depthwise_mac": shortconv_depthwise_mac,
            "total_product_terms": (
                shortconv_gate_mul + shortconv_depthwise_mac
            ),
            "resident_state_elements_int32": shortconv_depthwise_mac,
            "resident_state_bytes_int32": shortconv_depthwise_mac * 4,
            "state_append_bytes_per_token_int32": (
                SHORTCONV_LAYERS * SHORTCONV_HIDDEN * 4
            ),
            "conv_weight_bytes_f32": shortconv_depthwise_mac * 4,
            "candidate_shared_vector_mul_commands": SHORTCONV_LAYERS * 2,
            "candidate_conv_reduce_commands": SHORTCONV_LAYERS * 4,
            "candidate_known_rtl_cycles": (
                shortconv_known_cycles_per_layer * SHORTCONV_LAYERS
            ),
            "generated_core_commands_per_layer": (
                GENERATED_SHORTCONV_CORE_COMMANDS_PER_LAYER
            ),
            "generated_core_cmodel_cycles_per_layer": (
                GENERATED_SHORTCONV_CORE_CMODEL_CYCLES_PER_LAYER
            ),
            "generated_core_cmodel_cycles_per_token": (
                GENERATED_SHORTCONV_CORE_CMODEL_CYCLES_PER_LAYER
                * SHORTCONV_LAYERS
            ),
            "generated_core_budget_headroom_cycles": (
                300_000
                - GENERATED_SHORTCONV_CORE_CMODEL_CYCLES_PER_LAYER
                * SHORTCONV_LAYERS
            ),
            "integration_pending_components": [
                "input_projection_fp32_requantize",
                "output_projection_compact_requantize",
                "persistent_l1_state_binding",
                "lfm2_full_graph_frontend",
            ],
            "target_extra_cycles_max": 300_000,
        },
        "f32_parameter_elements": f32_elements,
        "f32_parameter_bytes": f32_bytes,
        "direct_fixed_bytes": direct_fixed_bytes,
        "native_fixed_bytes": native_fixed_bytes,
        "linear_program_commands_min": linear_program_commands_min,
        "linear_program_bytes_min": linear_program_bytes_min,
        "contexts": contexts,
        "target_cycles_per_token": TARGET_CYCLES_PER_TOKEN,
        "requirements": {
            "ddr_sustained_target_bytes_per_second": 640_000_000,
            "cpu_cycles_max": 100_000,
            "doorbells_per_token": 1,
            "matrix_ready_window_issue_percent_min": 95,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--indent", type=int, default=2)
    arguments = parser.parse_args()
    print(
        json.dumps(
            build_budget(arguments.model),
            ensure_ascii=False,
            indent=arguments.indent,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
