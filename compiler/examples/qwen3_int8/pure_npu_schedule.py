#!/usr/bin/env python3
"""Build the compile-time Qwen3 program expected by the pure-NPU backend.

The schedule is deliberately independent of the host chat loop.  It records
all numerical work needed for one decode token and names the hardware macro
operations that must lower it to the existing DMA, Matrix and Complex
instructions.  Runtime scalar inputs are restricted to token/position state;
model dimensions, tensor indices, quantization formats and loop bounds are
compile-time values.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 3072
LAYER_COUNT = 28
HEAD_COUNT = 16
KV_HEAD_COUNT = 8
HEAD_DIM = 128
QUERY_WIDTH = HEAD_COUNT * HEAD_DIM
KV_WIDTH = KV_HEAD_COUNT * HEAD_DIM
VOCAB_SIZE = 151936
VOCAB_CHUNK = 4096
GROUP_SIZE = 32


@dataclass(frozen=True)
class ProgramOp:
    id: str
    macro: str
    engine: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    parameters: dict[str, Any]


def _linear_tensor_index(layer: int, operation: int) -> int:
    return 114 + layer * 14 + operation * 2


def _norm_tensor_index(layer: int, offset: int) -> int:
    return 1 + layer * 4 + offset


def _linear(
    op_id: str,
    source: str,
    destination: str,
    weight_index: int,
    rows: int,
    inner: int,
    columns: int,
    bits: int,
    *,
    final_layout: str = "row_major",
) -> ProgramOp:
    return ProgramOp(
        id=op_id,
        macro="GROUPED_LINEAR",
        engine="matrix_complex",
        inputs=(source, f"tensor[{weight_index}]", f"tensor[{weight_index + 1}]"),
        outputs=(destination,),
        parameters={
            "rows": rows,
            "inner": inner,
            "columns": columns,
            "weight_bits": bits,
            "activation_bits": bits,
            "group_size": GROUP_SIZE,
            "column_block": 3072,
            "matrix_opcode": "DIRECT_GEMM",
            "accumulate_opcode": "COMPLEX_FP32_MAC",
            "final_opcode": "COMPLEX_FP32_REQUANTIZE",
            "final_dtype": "int16",
            "final_layout": final_layout,
            "weight_resident": True,
            "cpu_panel_conversion": False,
        },
    )


def _pack_activation(
    op_id: str,
    source: str,
    destination: str,
    length: int,
    bits: int,
    qparams: str,
) -> ProgramOp:
    if bits not in (4, 8):
        raise ValueError("packed Matrix activations must be INT4 or INT8")
    return ProgramOp(
        id=op_id,
        macro="PACK_ACTIVATION",
        engine="complex",
        inputs=(source, qparams),
        outputs=(destination,),
        parameters={
            "rows": 1,
            "length": length,
            "source_dtype": "int16",
            "destination_dtype": f"int{bits}",
            "opcode": "COMPLEX_REQUANTIZE",
            "layout": (
                "packed_nibbles_low_first"
                if bits == 4
                else "direct_compact_a_m1"
            ),
            "matrix_compact_a": bits == 8,
            "odd_int4_high_nibble": "zero",
            "compile_time_parameters": True,
            "cpu_panel_conversion": False,
        },
    )


def build_decode_schedule(max_context: int = 32) -> dict[str, Any]:
    """Return a complete static program for one Qwen3-0.6B decode token."""

    if max_context < 1:
        raise ValueError("max_context must be positive")

    ops: list[ProgramOp] = [
        ProgramOp(
            id="embedding",
            macro="EMBEDDING_GATHER",
            engine="dma",
            inputs=("token_id", "tensor[0]"),
            outputs=("hidden",),
            parameters={
                "rows": 1,
                "width": HIDDEN_SIZE,
                "source_dtype": "int16",
                "destination_dtype": "int16",
                "opcode": "DMA_GATHER_ND",
                "output_scale": "calibration.embedding_output_scale",
                "compile_time_prequantized": True,
            },
        )
    ]

    for layer in range(LAYER_COUNT):
        prefix = f"layer{layer}"
        ops.append(ProgramOp(
            id=f"{prefix}.input_norm",
            macro="RMS_NORM",
            engine="complex",
            inputs=("hidden", f"tensor[{_norm_tensor_index(layer, 0)}]"),
            outputs=(f"{prefix}.normalized",),
            parameters={
                "rows": 1,
                "width": HIDDEN_SIZE,
                "opcode": "COMPLEX_NORM",
                "slice": True,
                "scales": f"calibration.{prefix}.input_norm",
            },
        ))
        ops.append(_pack_activation(
            f"{prefix}.input_pack_w4",
            f"{prefix}.normalized",
            f"{prefix}.normalized.int4",
            HIDDEN_SIZE,
            4,
            f"calibration.{prefix}.input_pack_w4",
        ))
        ops.extend((
            _linear(f"{prefix}.q", f"{prefix}.normalized.int4", f"{prefix}.q_raw",
                    _linear_tensor_index(layer, 0), 1, HIDDEN_SIZE,
                    QUERY_WIDTH, 4),
            _linear(f"{prefix}.k", f"{prefix}.normalized.int4", f"{prefix}.k_raw",
                    _linear_tensor_index(layer, 1), 1, HIDDEN_SIZE,
                    KV_WIDTH, 4),
            _linear(f"{prefix}.v", f"{prefix}.normalized.int4", f"{prefix}.v",
                    _linear_tensor_index(layer, 2), 1, HIDDEN_SIZE,
                    KV_WIDTH, 4),
        ))
        ops.extend((
            ProgramOp(
                id=f"{prefix}.q_norm_rope",
                macro="HEAD_NORM_ROPE",
                engine="complex",
                inputs=(f"{prefix}.q_raw",
                        f"tensor[{_norm_tensor_index(layer, 2)}]",
                        "rope_coefficients", "position"),
                outputs=(f"{prefix}.q",),
                parameters={
                    "heads": HEAD_COUNT,
                    "head_dim": HEAD_DIM,
                    "opcodes": ["COMPLEX_NORM", "COMPLEX_ROPE"],
                    "coefficient_generation": "compile_time",
                },
            ),
            ProgramOp(
                id=f"{prefix}.k_norm_rope",
                macro="HEAD_NORM_ROPE",
                engine="complex",
                inputs=(f"{prefix}.k_raw",
                        f"tensor[{_norm_tensor_index(layer, 3)}]",
                        "rope_coefficients", "position"),
                outputs=(f"{prefix}.k",),
                parameters={
                    "heads": KV_HEAD_COUNT,
                    "head_dim": HEAD_DIM,
                    "opcodes": ["COMPLEX_NORM", "COMPLEX_ROPE"],
                    "coefficient_generation": "compile_time",
                },
            ),
            ProgramOp(
                id=f"{prefix}.kv_append",
                macro="KV_APPEND",
                engine="dma",
                inputs=(f"{prefix}.k", f"{prefix}.v", "position"),
                outputs=(f"kv[{layer}].k", f"kv[{layer}].v"),
                parameters={
                    "kv_heads": KV_HEAD_COUNT,
                    "head_dim": HEAD_DIM,
                    "layout": "matrix_panel_ready",
                    "opcode": "DMA_COPY_1D",
                },
            ),
            ProgramOp(
                id=f"{prefix}.qk",
                macro="QK_MATMUL",
                engine="matrix_complex",
                inputs=(f"{prefix}.q", f"kv[{layer}].k", "valid_context"),
                outputs=(f"{prefix}.scores",),
                parameters={
                    "query_heads": HEAD_COUNT,
                    "kv_heads": KV_HEAD_COUNT,
                    "head_dim": HEAD_DIM,
                    "max_context": max_context,
                    "matrix_opcode": "DIRECT_GEMM",
                    "scale": 1.0 / (HEAD_DIM ** 0.5),
                },
            ),
            ProgramOp(
                id=f"{prefix}.softmax",
                macro="CAUSAL_SOFTMAX",
                engine="complex",
                inputs=(f"{prefix}.scores", "valid_context"),
                outputs=(f"{prefix}.probabilities",),
                parameters={
                    "rows": HEAD_COUNT,
                    "length": max_context,
                    "opcode": "COMPLEX_SOFTMAX",
                    "mask_mode": "valid_length",
                    "slice": True,
                },
            ),
            ProgramOp(
                id=f"{prefix}.pv",
                macro="PV_MATMUL",
                engine="matrix_complex",
                inputs=(f"{prefix}.probabilities", f"kv[{layer}].v",
                        "valid_context"),
                outputs=(f"{prefix}.context",),
                parameters={
                    "query_heads": HEAD_COUNT,
                    "kv_heads": KV_HEAD_COUNT,
                    "head_dim": HEAD_DIM,
                    "max_context": max_context,
                    "matrix_opcode": "DIRECT_GEMM",
                },
            ),
            _pack_activation(
                f"{prefix}.context_pack_w4",
                f"{prefix}.context",
                f"{prefix}.context.int4",
                QUERY_WIDTH,
                4,
                f"calibration.{prefix}.context_pack_w4",
            ),
            _linear(f"{prefix}.o", f"{prefix}.context.int4", f"{prefix}.attention",
                    _linear_tensor_index(layer, 3), 1, QUERY_WIDTH,
                    HIDDEN_SIZE, 4),
            ProgramOp(
                id=f"{prefix}.residual0",
                macro="RESIDUAL_ADD",
                engine="complex",
                inputs=("hidden", f"{prefix}.attention"),
                outputs=("hidden",),
                parameters={
                    "rows": 1,
                    "length": HIDDEN_SIZE,
                    "opcode": "COMPLEX_ADD_RESCALE",
                    "scales": f"calibration.{prefix}.residual0",
                },
            ),
            ProgramOp(
                id=f"{prefix}.post_norm",
                macro="RMS_NORM",
                engine="complex",
                inputs=("hidden", f"tensor[{_norm_tensor_index(layer, 1)}]"),
                outputs=(f"{prefix}.post_normalized",),
                parameters={
                    "rows": 1,
                    "width": HIDDEN_SIZE,
                    "opcode": "COMPLEX_NORM",
                    "slice": True,
                    "scales": f"calibration.{prefix}.post_norm",
                },
            ),
            _pack_activation(
                f"{prefix}.post_norm_pack_w8",
                f"{prefix}.post_normalized",
                f"{prefix}.post_normalized.int8",
                HIDDEN_SIZE,
                8,
                f"calibration.{prefix}.post_norm_pack_w8",
            ),
            _linear(f"{prefix}.gate", f"{prefix}.post_normalized.int8",
                    f"{prefix}.gate_raw", _linear_tensor_index(layer, 4),
                    1, HIDDEN_SIZE, INTERMEDIATE_SIZE, 8),
            _linear(f"{prefix}.up", f"{prefix}.post_normalized.int8",
                    f"{prefix}.up", _linear_tensor_index(layer, 5),
                    1, HIDDEN_SIZE, INTERMEDIATE_SIZE, 8),
            ProgramOp(
                id=f"{prefix}.swiglu",
                macro="SWIGLU",
                engine="complex",
                inputs=(f"{prefix}.gate_raw", f"{prefix}.up"),
                outputs=(f"{prefix}.gate",),
                parameters={
                    "rows": 1,
                    "length": INTERMEDIATE_SIZE,
                    "opcodes": ["COMPLEX_ACT", "COMPLEX_MUL_RESCALE"],
                    "activation": "silu",
                    "scales": f"calibration.{prefix}.swiglu",
                },
            ),
            _pack_activation(
                f"{prefix}.gate_pack_w8",
                f"{prefix}.gate",
                f"{prefix}.gate.int8",
                INTERMEDIATE_SIZE,
                8,
                f"calibration.{prefix}.gate_pack_w8",
            ),
            _linear(f"{prefix}.down", f"{prefix}.gate.int8",
                    f"{prefix}.mlp", _linear_tensor_index(layer, 6),
                    1, INTERMEDIATE_SIZE, HIDDEN_SIZE, 8),
            ProgramOp(
                id=f"{prefix}.residual1",
                macro="RESIDUAL_ADD",
                engine="complex",
                inputs=("hidden", f"{prefix}.mlp"),
                outputs=("hidden",),
                parameters={
                    "rows": 1,
                    "length": HIDDEN_SIZE,
                    "opcode": "COMPLEX_ADD_RESCALE",
                    "scales": f"calibration.{prefix}.residual1",
                },
            ),
        ))

    ops.append(ProgramOp(
        id="final_norm",
        macro="RMS_NORM",
        engine="complex",
        inputs=("hidden", "tensor[113]"),
        outputs=("final_hidden",),
        parameters={
            "rows": 1,
            "width": HIDDEN_SIZE,
            "opcode": "COMPLEX_NORM",
            "slice": True,
            "scales": "calibration.final_norm",
        },
    ))
    ops.append(_pack_activation(
        "final_norm_pack_w4",
        "final_hidden",
        "final_hidden.int4",
        HIDDEN_SIZE,
        4,
        "calibration.final_norm_pack_w4",
    ))

    vocab_chunks = (VOCAB_SIZE + VOCAB_CHUNK - 1) // VOCAB_CHUNK
    for chunk in range(vocab_chunks):
        columns = min(VOCAB_CHUNK, VOCAB_SIZE - chunk * VOCAB_CHUNK)
        ops.append(_linear(
            f"lm_head.{chunk}", "final_hidden.int4", f"logits_chunk[{chunk}]",
            506 + chunk * 2, 1, HIDDEN_SIZE, columns, 4,
        ))
        ops.append(ProgramOp(
            id=f"lm_head.argmax.{chunk}",
            macro="ARGMAX_SLICE",
            engine="complex",
            inputs=(f"logits_chunk[{chunk}]",),
            outputs=("next_token",),
            parameters={
                "length": columns,
                "instruction_slice_length": 256,
                "instruction_count": (columns + 255) // 256,
                "index_base": chunk * VOCAB_CHUNK,
                "opcode": "COMPLEX_ARGMAX",
                "slice_role": "final" if chunk + 1 == vocab_chunks else "partial",
            },
        ))

    return {
        "format": "transformer_npu.static_program",
        "version": 1,
        "model": "Qwen3-0.6B",
        "mode": "decode_one_token",
        "compile_time": {
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "layers": LAYER_COUNT,
            "head_count": HEAD_COUNT,
            "kv_head_count": KV_HEAD_COUNT,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB_SIZE,
            "max_context": max_context,
            "group_size": GROUP_SIZE,
        },
        "runtime_inputs": ["token_id", "position", "valid_context"],
        "cpu_contract": {
            "allowed": [
                "write token_id/position/valid_context",
                "ring program doorbell",
                "wait for completion interrupt",
                "read next_token",
            ],
            "forbidden": [
                "floating-point arithmetic",
                "activation quantization",
                "panel packing or unpacking",
                "per-command MMIO submission",
                "tensor copies between operators",
            ],
        },
        "required_hardware": {
            "existing": [
                "DMA_COPY_1D", "DIRECT_GEMM", "COMPLEX_NORM",
                "COMPLEX_ROPE", "COMPLEX_SOFTMAX", "COMPLEX_ACT",
                "COMPLEX_ADD_RESCALE", "COMPLEX_MUL_RESCALE",
                "COMPLEX_REQUANTIZE packed INT4 destination",
                "COMPLEX_FP32_MAC", "COMPLEX_FP32_REQUANTIZE",
                "COMPLEX_ARGMAX", "DMA_GATHER_ND", "PROGRAM_EXEC",
                "Matrix compact-A input mode",
            ],
            "to_implement": [
                "GROUPED_LINEAR sequencer",
                "KV matrix-panel-ready layout",
            ],
        },
        "operations": [asdict(op) for op in ops],
        "host_fallback_count": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-context", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    schedule = build_decode_schedule(args.max_context)
    encoded = json.dumps(schedule, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
