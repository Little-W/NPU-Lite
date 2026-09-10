#!/usr/bin/env python3
"""Build the native-NPU decode plan and bandwidth budget for Qwen3.5-0.8B.

The planner consumes the official nested ``text_config`` and emits a static
operator inventory.  It deliberately stops before weight packing: a deployer
must first validate the reduced-width recurrent state against the downloaded
checkpoint before it may claim the 2 token/s target.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


FORMAT = "transformer_npu.qwen35_native_decode_plan.v1"
DEFAULT_GROUP_SIZE = 128
DEFAULT_L1_BYTES = 1536 * 1024
DEFAULT_CLOCK_HZ = 100_000_000
DEFAULT_BUS_BYTES = 8


class Qwen35PlanError(ValueError):
    """The checkpoint configuration cannot form the supported text plan."""


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise Qwen35PlanError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class Qwen35TextConfig:
    hidden_size: int
    intermediate_size: int
    layer_types: tuple[str, ...]
    vocabulary: int
    full_heads: int
    full_kv_heads: int
    full_head_dim: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    linear_conv_kernel: int
    recurrent_dtype: str
    rms_norm_epsilon: float

    @property
    def layer_count(self) -> int:
        return len(self.layer_types)

    @property
    def linear_layer_count(self) -> int:
        return self.layer_types.count("linear_attention")

    @property
    def full_layer_count(self) -> int:
        return self.layer_types.count("full_attention")

    @classmethod
    def load(cls, config_path: Path) -> "Qwen35TextConfig":
        document = json.loads(config_path.read_text(encoding="utf-8"))
        if document.get("model_type") != "qwen3_5":
            raise Qwen35PlanError("model_type must be qwen3_5")
        text = document.get("text_config")
        if not isinstance(text, Mapping) or text.get("model_type") != "qwen3_5_text":
            raise Qwen35PlanError("config has no qwen3_5_text text_config")
        layers = text.get("layer_types")
        if not isinstance(layers, list) or not layers:
            raise Qwen35PlanError("text_config.layer_types must be a non-empty array")
        layer_types = tuple(str(item) for item in layers)
        if any(item not in ("linear_attention", "full_attention") for item in layer_types):
            raise Qwen35PlanError("unsupported Qwen3.5 layer type")
        declared_layers = _positive_int(text.get("num_hidden_layers"), "num_hidden_layers")
        if len(layer_types) != declared_layers:
            raise Qwen35PlanError("layer_types length differs from num_hidden_layers")
        full_heads = _positive_int(text.get("num_attention_heads"), "num_attention_heads")
        full_kv_heads = _positive_int(text.get("num_key_value_heads"), "num_key_value_heads")
        if full_heads % full_kv_heads:
            raise Qwen35PlanError("full attention heads must divide into KV groups")
        linear_key_heads = _positive_int(
            text.get("linear_num_key_heads"), "linear_num_key_heads"
        )
        linear_value_heads = _positive_int(
            text.get("linear_num_value_heads"), "linear_num_value_heads"
        )
        if linear_value_heads % linear_key_heads:
            raise Qwen35PlanError("linear value heads must divide into key groups")
        recurrent_dtype = str(text.get("mamba_ssm_dtype", ""))
        if recurrent_dtype != "float32":
            raise Qwen35PlanError("official recurrent-state contract must be float32")
        epsilon = float(text.get("rms_norm_eps", 0.0))
        if epsilon <= 0.0:
            raise Qwen35PlanError("rms_norm_eps must be positive")
        return cls(
            hidden_size=_positive_int(text.get("hidden_size"), "hidden_size"),
            intermediate_size=_positive_int(
                text.get("intermediate_size"), "intermediate_size"
            ),
            layer_types=layer_types,
            vocabulary=_positive_int(text.get("vocab_size"), "vocab_size"),
            full_heads=full_heads,
            full_kv_heads=full_kv_heads,
            full_head_dim=_positive_int(text.get("head_dim"), "head_dim"),
            linear_key_heads=linear_key_heads,
            linear_value_heads=linear_value_heads,
            linear_key_dim=_positive_int(
                text.get("linear_key_head_dim"), "linear_key_head_dim"
            ),
            linear_value_dim=_positive_int(
                text.get("linear_value_head_dim"), "linear_value_head_dim"
            ),
            linear_conv_kernel=_positive_int(
                text.get("linear_conv_kernel_dim"), "linear_conv_kernel_dim"
            ),
            recurrent_dtype=recurrent_dtype,
            rms_norm_epsilon=epsilon,
        )


def _linear_weights(config: Qwen35TextConfig, layer_type: str) -> int:
    hidden = config.hidden_size
    mlp = 3 * hidden * config.intermediate_size
    if layer_type == "linear_attention":
        key_width = config.linear_key_heads * config.linear_key_dim
        value_width = config.linear_value_heads * config.linear_value_dim
        mixer = (
            hidden * (2 * key_width + value_width)
            + hidden * value_width
            + hidden * config.linear_value_heads * 2
            + value_width * hidden
        )
        return mixer + mlp
    query_width = config.full_heads * config.full_head_dim
    kv_width = config.full_kv_heads * config.full_head_dim
    mixer = hidden * (2 * query_width) + hidden * kv_width * 2 + query_width * hidden
    return mixer + mlp


def build_decode_plan(
    config: Qwen35TextConfig,
    *,
    context_tokens: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    l1_bytes: int = DEFAULT_L1_BYTES,
    clock_hz: int = DEFAULT_CLOCK_HZ,
    bus_bytes: int = DEFAULT_BUS_BYTES,
) -> dict[str, Any]:
    """Return a static decode inventory and conservative DDR lower bounds."""

    for value, label in (
        (context_tokens, "context_tokens"),
        (group_size, "group_size"),
        (l1_bytes, "l1_bytes"),
        (clock_hz, "clock_hz"),
        (bus_bytes, "bus_bytes"),
    ):
        _positive_int(value, label)
    if group_size % 16:
        raise Qwen35PlanError("group_size must be a multiple of 16")

    hidden = config.hidden_size
    embedding_weights = config.vocabulary * hidden
    layer_weights = [
        _linear_weights(config, layer_type) for layer_type in config.layer_types
    ]
    matrix_weight_parameters = embedding_weights + sum(layer_weights)
    gdn_aux_parameters = config.linear_layer_count * (
        (2 * config.linear_value_heads)
        + config.linear_value_dim
        + (
            (2 * config.linear_key_heads * config.linear_key_dim)
            + (config.linear_value_heads * config.linear_value_dim)
        ) * config.linear_conv_kernel
    )
    full_attention_norm_parameters = (
        config.full_layer_count * 2 * config.full_head_dim
    )
    decoder_norm_parameters = config.layer_count * 2 * hidden + hidden
    auxiliary_parameters = (
        gdn_aux_parameters
        + full_attention_norm_parameters
        + decoder_norm_parameters
    )
    total_parameters = matrix_weight_parameters + auxiliary_parameters
    int4_weight_bytes = (matrix_weight_parameters + 1) // 2
    # Norm, four-tap convolution, A_log and dt_bias tensors are small and
    # remain BF16 until an accuracy run justifies a narrower representation.
    bf16_auxiliary_bytes = auxiliary_parameters * 2
    quant_group_count = sum(
        (weight_count + group_size - 1) // group_size
        for weight_count in [embedding_weights, *layer_weights]
    )
    # CQ32 stores one shared exponent, sixteen signed scale mantissas and
    # sixteen packed 4-bit zero points in one aligned 32-byte record.  This is
    # two bytes per group/output channel while retaining affine zero points.
    # The existing MQR1 stream consumes twelve bytes per channel.
    compact_quant_bytes = quant_group_count * 2
    mqr1_quant_bytes = quant_group_count * 12

    state_elements_per_layer = (
        config.linear_value_heads
        * config.linear_key_dim
        * config.linear_value_dim
    )
    state_elements = state_elements_per_layer * config.linear_layer_count
    recurrent_fp32_bytes = state_elements * 4
    recurrent_bf16_bytes = state_elements * 2
    recurrent_rows = (
        config.linear_layer_count
        * config.linear_value_heads
        * config.linear_key_dim
    )
    recurrent_int8_block_bytes = state_elements + recurrent_rows * 2
    # Every decode step reads the previous state and writes the updated state.
    recurrent_fp32_traffic = recurrent_fp32_bytes * 2
    recurrent_bf16_traffic = recurrent_bf16_bytes * 2
    recurrent_int8_block_traffic = recurrent_int8_block_bytes * 2

    kv_elements_per_token = (
        config.full_layer_count
        * 2
        * config.full_kv_heads
        * config.full_head_dim
    )
    kv_int8_read_bytes = kv_elements_per_token * context_tokens
    kv_int8_append_bytes = kv_elements_per_token

    compact_fp32_bytes = (
        int4_weight_bytes
        + bf16_auxiliary_bytes
        + compact_quant_bytes
        + recurrent_fp32_traffic
        + kv_int8_read_bytes
        + kv_int8_append_bytes
    )
    compact_bf16_bytes = (
        int4_weight_bytes
        + bf16_auxiliary_bytes
        + compact_quant_bytes
        + recurrent_bf16_traffic
        + kv_int8_read_bytes
        + kv_int8_append_bytes
    )
    current_mqr1_fp32_bytes = (
        int4_weight_bytes
        + bf16_auxiliary_bytes
        + mqr1_quant_bytes
        + recurrent_fp32_traffic
        + kv_int8_read_bytes
        + kv_int8_append_bytes
    )
    compact_int8_block_bytes = (
        int4_weight_bytes
        + bf16_auxiliary_bytes
        + compact_quant_bytes
        + recurrent_int8_block_traffic
        + kv_int8_read_bytes
        + kv_int8_append_bytes
    )
    bytes_per_second = clock_hz * bus_bytes

    operations: list[dict[str, Any]] = [{
        "id": "embedding",
        "engine": "dma",
        "macro": "EMBEDDING_GATHER",
        "output_dtype": "int16",
    }]
    for layer, layer_type in enumerate(config.layer_types):
        prefix = f"layer{layer}"
        operations.append({
            "id": f"{prefix}.input_norm",
            "engine": "complex",
            "macro": "RMS_NORM",
        })
        if layer_type == "linear_attention":
            operations.extend((
                {
                    "id": f"{prefix}.gdn_projections",
                    "engine": "matrix",
                    "macro": "GDN_QKV_Z_B_A_W4A8",
                    "outputs": ["qkv", "z", "beta_pre", "decay_pre"],
                },
                {
                    "id": f"{prefix}.causal_conv4_silu",
                    "engine": "complex",
                    "macro": "DEPTHWISE_CAUSAL_CONV_SILU",
                    "kernel": config.linear_conv_kernel,
                },
                {
                    "id": f"{prefix}.gdn_recurrent",
                    "engine": "matrix_complex",
                    "macro": "GATED_DELTA_RECURRENT_STEP",
                    "official_state_dtype": config.recurrent_dtype,
                    "candidate_state_dtypes": ["bfloat16", "int8_per_row_scale"],
                    "state_elements": state_elements_per_layer,
                    "equations": [
                        "S=exp(g)*S",
                        "delta=sigmoid(b)*(v-k^T*S)",
                        "S=S+k*delta^T",
                        "y=q^T*S/sqrt(key_dim)",
                    ],
                },
                {
                    "id": f"{prefix}.gated_norm",
                    "engine": "complex",
                    "macro": "GATED_RMS_NORM",
                },
                {
                    "id": f"{prefix}.out_proj",
                    "engine": "matrix",
                    "macro": "W4A8_LINEAR",
                },
            ))
        else:
            operations.extend((
                {
                    "id": f"{prefix}.qkv_gate",
                    "engine": "matrix_complex",
                    "macro": "GATED_QKV_W4A8",
                },
                {
                    "id": f"{prefix}.rope_attention",
                    "engine": "matrix_complex",
                    "macro": "GROUPED_CAUSAL_ATTENTION",
                    "kv_dtype": "int8",
                },
                {
                    "id": f"{prefix}.out_proj",
                    "engine": "matrix",
                    "macro": "W4A8_LINEAR",
                },
            ))
        operations.extend((
            {
                "id": f"{prefix}.residual0",
                "engine": "complex",
                "macro": "ADD_RESCALE",
            },
            {
                "id": f"{prefix}.post_norm_mlp",
                "engine": "matrix_complex",
                "macro": "RMS_NORM_SWIGLU_W4A8",
            },
            {
                "id": f"{prefix}.residual1",
                "engine": "complex",
                "macro": "ADD_RESCALE",
            },
        ))
    operations.extend((
        {"id": "final_norm", "engine": "complex", "macro": "RMS_NORM"},
        {
            "id": "lm_head_argmax",
            "engine": "matrix_complex",
            "macro": "TIED_W4A8_LM_HEAD_STREAMING_ARGMAX",
        },
    ))

    def bandwidth_case(total_bytes: int) -> dict[str, Any]:
        cycles = (total_bytes + bus_bytes - 1) // bus_bytes
        return {
            "bytes_per_token": total_bytes,
            "minimum_cycles": cycles,
            "minimum_seconds": total_bytes / bytes_per_second,
            "maximum_token_s": bytes_per_second / total_bytes,
        }

    return {
        "format": FORMAT,
        "model": "Qwen3.5-0.8B text decoder",
        "mode": "decode_one_token",
        "configuration": {
            "hidden_size": hidden,
            "intermediate_size": config.intermediate_size,
            "layers": config.layer_count,
            "linear_attention_layers": config.linear_layer_count,
            "full_attention_layers": config.full_layer_count,
            "vocabulary": config.vocabulary,
            "context_tokens": context_tokens,
            "group_size": group_size,
            "l1_bytes": l1_bytes,
            "clock_hz": clock_hz,
            "bus_bytes": bus_bytes,
        },
        "weights": {
            "parameter_count": total_parameters,
            "matrix_parameter_count": matrix_weight_parameters,
            "auxiliary_parameter_count": auxiliary_parameters,
            "int4_bytes": int4_weight_bytes,
            "bf16_auxiliary_bytes": bf16_auxiliary_bytes,
            "packed_weight_bytes": int4_weight_bytes + bf16_auxiliary_bytes,
            "compact_scale_zero_point_bytes": compact_quant_bytes,
            "compact_record_format": "CQ32_shared_exponent_int8_scale_int4_zero_point",
            "current_mqr1_bytes": mqr1_quant_bytes,
        },
        "state": {
            "gdn_elements_per_layer": state_elements_per_layer,
            "gdn_total_elements": state_elements,
            "gdn_fp32_resident_bytes": recurrent_fp32_bytes,
            "gdn_bf16_resident_bytes": recurrent_bf16_bytes,
            "gdn_int8_per_row_resident_bytes": recurrent_int8_block_bytes,
            "full_attention_int8_kv_read_bytes": kv_int8_read_bytes,
            "full_attention_int8_kv_append_bytes": kv_int8_append_bytes,
        },
        "bandwidth_lower_bounds": {
            "current_mqr1_fp32_state": bandwidth_case(current_mqr1_fp32_bytes),
            "compact_qparams_fp32_state": bandwidth_case(compact_fp32_bytes),
            "compact_qparams_bf16_state_candidate": bandwidth_case(compact_bf16_bytes),
            "compact_qparams_int8_per_row_state_candidate": bandwidth_case(
                compact_int8_block_bytes
            ),
        },
        "runtime_inputs": ["token_id", "position", "valid_context"],
        "operations": operations,
        "required_new_hardware": [
            "BF16/FP32 Gated DeltaNet recurrent-state streaming",
            "INT8 per-row-scaled Gated DeltaNet state mode",
            "four-tap depthwise causal-convolution state",
            "L2-normalized Q/K recurrent matrix-vector products",
            "sigmoid/softplus/exp parameter pipeline",
            "compact per-group scale/zero-point Matrix requant records",
        ],
        "validation_gates": [
            "official FP32-state first-token top-1 match",
            "BF16-state first-token and multi-turn token-sequence match",
            "INT8-state first-token, 4K and multi-turn token-sequence match",
            "CModel complete-token functional match",
            "SoC short-context <= 50000000 cycles",
            "SoC 4K-context <= 55555556 cycles",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--context-tokens", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config_path = args.model / "config.json" if args.model.is_dir() else args.model
    result = build_decode_plan(
        Qwen35TextConfig.load(config_path), context_tokens=args.context_tokens
    )
    encoded = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
