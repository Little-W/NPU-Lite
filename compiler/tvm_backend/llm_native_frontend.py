#!/usr/bin/env python3
"""Model-neutral LLM decode front end for the static NPU compiler.

This is the common boundary between model readers and the TVM/NPU lowering
backend.  It deliberately describes only hardware operations and scalar
runtime inputs: CPU code is not permitted to appear as a numerical operator.
Qwen is read from a Hugging Face ``config.json`` and LFM2 from GGUF metadata.
The resulting IR is consumed by the existing static AOT/NPU code generators.
"""

from __future__ import annotations

import dataclasses
import argparse
import json
import sys
from pathlib import Path
from typing import Any

from compiler.tvm_backend.quantization_contract import (
    MATRIX_REQUANT_RECORD_BYTES,
    MATRIX_REQUANT_RECORD_SLOTS,
    MATRIX_REQUANT_SLOT_BYTES,
    QuantizationContractError,
    awq_matrix_contract,
)


_REPOSITORY = Path(__file__).resolve().parents[2]
if str(_REPOSITORY) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY))


class LlmFrontendError(ValueError):
    """A model cannot be lowered into the native decode operator subset."""


@dataclasses.dataclass(frozen=True)
class LlmModelSpec:
    family: str
    layers: int
    hidden: int
    ffn: int
    vocab: int
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    matrix_quantization: dict[str, Any] | None = None


def _positive(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LlmFrontendError(f"{name} must be a positive integer")
    return value


def load_qwen_spec(
    config_path: str | Path,
    *,
    require_awq: bool = False,
) -> LlmModelSpec:
    """Load Qwen2/Qwen3 geometry without importing Transformers or TVM."""

    path = Path(config_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LlmFrontendError(f"cannot read {path}: {error}") from error
    family = raw.get("model_type")
    if family not in ("qwen2", "qwen3"):
        raise LlmFrontendError("model_type must be qwen2 or qwen3")
    hidden = _positive(raw.get("hidden_size"), "hidden_size")
    heads = _positive(raw.get("num_attention_heads"), "num_attention_heads")
    head_dim = raw.get("head_dim", hidden // heads if hidden % heads == 0 else 0)
    raw_quantization = raw.get("quantization_config")
    if require_awq and raw_quantization is None:
        raise LlmFrontendError(
            "this Qwen static NPU entry point requires an AWQ quantization_config"
        )
    quantization = None
    if raw_quantization is not None:
        try:
            quantization = awq_matrix_contract(raw_quantization).as_dict()
        except QuantizationContractError as error:
            raise LlmFrontendError(f"unsupported Qwen quantization: {error}") from error
    result = LlmModelSpec(
        family=str(family),
        layers=_positive(raw.get("num_hidden_layers"), "num_hidden_layers"),
        hidden=hidden,
        ffn=_positive(raw.get("intermediate_size"), "intermediate_size"),
        vocab=_positive(raw.get("vocab_size"), "vocab_size"),
        heads=heads,
        kv_heads=_positive(raw.get("num_key_value_heads"), "num_key_value_heads"),
        head_dim=_positive(head_dim, "head_dim"),
        matrix_quantization=quantization,
    )
    if result.heads % result.kv_heads or result.heads * result.head_dim != hidden:
        raise LlmFrontendError("Qwen attention geometry is inconsistent")
    return result


def load_lfm2_spec(gguf_path: str | Path) -> LlmModelSpec:
    """Load the LFM2 topology from the repository's dependency-free GGUF reader."""

    from compiler.traditional.lfm2_gguf import read_gguf

    model = read_gguf(gguf_path)
    metadata = model.metadata
    if metadata.get("general.architecture") != "lfm2":
        raise LlmFrontendError("GGUF general.architecture must be lfm2")
    return LlmModelSpec(
        family="lfm2",
        layers=_positive(metadata.get("lfm2.block_count"), "lfm2.block_count"),
        hidden=_positive(metadata.get("lfm2.embedding_length"), "lfm2.embedding_length"),
        ffn=_positive(metadata.get("lfm2.feed_forward_length"), "lfm2.feed_forward_length"),
        vocab=_positive(metadata.get("lfm2.vocab_size"), "lfm2.vocab_size"),
    )


def build_decode_ir(spec: LlmModelSpec, *, max_context: int) -> dict[str, Any]:
    """Build the model-independent static decode IR consumed by NPU lowering.

    Every listed operation is mapped to DMA, Matrix, or Complex.  The only
    runtime values are scalar token/position/context controls, so generated C
    needs only to update those values, doorbell the program, wait, read
    Argmax and print the token.
    """

    if max_context < 1:
        raise LlmFrontendError("max_context must be positive")
    operations: list[dict[str, Any]] = [
        {"id": "embedding", "macro": "EMBEDDING_GATHER", "engine": "dma"}
    ]
    for layer in range(spec.layers):
        prefix = f"layer{layer}"
        if spec.family in ("qwen2", "qwen3"):
            operations.extend(
                {"id": f"{prefix}.{name}", "macro": macro, "engine": engine}
                for name, macro, engine in (
                    ("input_norm", "RMS_NORM", "complex"),
                    ("q", "GROUPED_LINEAR", "matrix_complex"),
                    ("k", "GROUPED_LINEAR", "matrix_complex"),
                    ("v", "GROUPED_LINEAR", "matrix_complex"),
                    ("rope", "ROPE", "complex"),
                    ("kv_append", "KV_APPEND", "dma"),
                    ("qk", "QK_MATMUL", "matrix_complex"),
                    ("softmax", "CAUSAL_SOFTMAX", "complex"),
                    ("pv", "PV_MATMUL", "matrix_complex"),
                    ("o", "GROUPED_LINEAR", "matrix_complex"),
                    ("residual0", "RESIDUAL_ADD", "complex"),
                    ("post_norm", "RMS_NORM", "complex"),
                    ("gate", "GROUPED_LINEAR", "matrix_complex"),
                    ("up", "GROUPED_LINEAR", "matrix_complex"),
                    ("swiglu", "SWIGLU", "complex"),
                    ("down", "GROUPED_LINEAR", "matrix_complex"),
                    ("residual1", "RESIDUAL_ADD", "complex"),
                )
            )
        else:
            operations.extend(
                {"id": f"{prefix}.{name}", "macro": macro, "engine": engine}
                for name, macro, engine in (
                    ("norm", "RMS_NORM", "complex"),
                    ("mixer", "LFM2_MIXER", "matrix_complex"),
                    ("shortconv", "SHORTCONV_STATEFUL", "complex"),
                    ("ffn", "SWIGLU", "matrix_complex"),
                    ("residual", "RESIDUAL_ADD", "complex"),
                )
            )
    operations.extend((
        {"id": "final_norm", "macro": "RMS_NORM", "engine": "complex"},
        {"id": "lm_head", "macro": "GROUPED_LINEAR", "engine": "matrix_complex"},
        {"id": "argmax", "macro": "ARGMAX_SLICE", "engine": "complex"},
    ))
    result = {
        "format": "transformer_npu.llm_decode_ir.v1",
        "model": dataclasses.asdict(spec),
        "max_context": max_context,
        "runtime_inputs": ["token_id", "position", "valid_context"],
        "cpu_glue": ["write_scalar_inputs", "program_doorbell", "wait_irq_or_poll", "read_argmax", "uart_emit"],
        "host_numeric_operations": 0,
        "operations": operations,
    }
    if spec.matrix_quantization is not None:
        result["matrix_parameter_staging"] = {
            "format": "MQR1",
            "record_bytes": MATRIX_REQUANT_RECORD_BYTES,
            "profile_slot_bytes": MATRIX_REQUANT_SLOT_BYTES,
            "record_slots": MATRIX_REQUANT_RECORD_SLOTS,
            "resident_profile_slots": [1, 4],
            "source": "ddr_static_model_parameters",
            "transfer": "npu_dma_copy_1d_convert_none",
            "param_lock": 0,
            "synchronization": "event_producer_consumer_and_slot_reuse",
            "cpu_parameter_copies": 0,
            "dynamic_csr_updates": 0,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--qwen-config", type=Path)
    source.add_argument("--qwen-model")
    source.add_argument("--lfm2-gguf", type=Path)
    parser.add_argument("--max-context", type=int, default=64)
    parser.add_argument(
        "--require-awq",
        action="store_true",
        help="reject a Qwen config without the affine INT4 AWQ contract",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.qwen_config is not None:
        spec = load_qwen_spec(args.qwen_config, require_awq=args.require_awq)
    elif args.qwen_model is not None:
        # Reuse the Qwen exporter resolver so model IDs, snapshots and local
        # offline cache paths behave identically across front-end stages.
        from compiler.examples.qwen3_int8.run import resolve_model
        spec = load_qwen_spec(
            resolve_model(args.qwen_model, local_only=False) / "config.json",
            require_awq=args.require_awq,
        )
    else:
        spec = load_lfm2_spec(args.lfm2_gguf)
    encoded = json.dumps(build_decode_ir(spec, max_context=args.max_context),
                         ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
