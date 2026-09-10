#!/usr/bin/env python3
"""Build the first activation-replay-free Qwen2.5 AWQ command slice.

The emitted program accepts one scalar token ID in L1 and executes an INT8
embedding lookup, layer-0 input RMSNorm, and the complete layer-0 q_proj on
the NPU.  It deliberately identifies itself as a partial vertical slice and
cannot be packed as a ``Q25FUL1`` whole-token program.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from compiler.traditional import integer_requant, npu_assembler


FORMAT = "transformer_npu.qwen25_static_vertical_slice.v1"
TOKEN_INDEX_L1 = 0x10000
EMBEDDING_L1 = 0x11000
NORM_GAMMA_L1 = 0x12000
NORM_PARAMS_L1 = 0x12380
Q_PROJ_INPUT_L1 = 0x1000
Q_PROJ_OUTPUT_L1 = 0x50000
QWEN25_HIDDEN = 896
QWEN25_VOCAB = 151936
NORM_PARAMETER_BYTES = 64


class Qwen25VerticalSliceError(ValueError):
    """Input artifacts cannot produce the fixed numeric vertical slice."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25VerticalSliceError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise Qwen25VerticalSliceError(f"{path} must contain a JSON object")
    return value


def _calibration_scale(calibration: Mapping[str, Any], name: str) -> float:
    matches = [item for item in calibration.get("tensors", []) if item.get("name") == name]
    if len(matches) != 1:
        raise Qwen25VerticalSliceError(f"calibration must contain exactly one {name}")
    quantization = matches[0].get("quantization")
    if not isinstance(quantization, Mapping) or quantization.get("dtype") != "int8":
        raise Qwen25VerticalSliceError(f"{name} must have an INT8 calibration")
    scale = float(quantization.get("scale", 0.0))
    if not np.isfinite(scale) or scale <= 0.0 or int(quantization.get("zero_point", 1)) != 0:
        raise Qwen25VerticalSliceError(f"{name} has an invalid symmetric scale")
    return scale


def _load_first_segment(composition_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    composition = _read_json(composition_dir / "composition.json")
    segments = composition.get("segments")
    linears = composition.get("linears")
    if not isinstance(segments, list) or not segments or not isinstance(linears, list):
        raise Qwen25VerticalSliceError("composition has no Linear segments")
    segment = segments[0]
    linear = linears[int(segment.get("linear_index", -1))]
    if linear.get("name") != "model.layers.0.self_attn.q_proj":
        raise Qwen25VerticalSliceError("first composition segment is not layer-0 q_proj")
    if [int(value) for value in segment.get("columns", [])] != [0, QWEN25_HIDDEN]:
        raise Qwen25VerticalSliceError("layer-0 q_proj must be one complete 896-column segment")
    record = segment.get("assembler_document")
    if not isinstance(record, Mapping):
        raise Qwen25VerticalSliceError("first segment has no assembler document")
    path = composition_dir / str(record["file"])
    try:
        with path.open("rb") as source:
            source.seek(int(record["offset"]))
            raw = source.read(int(record["size_bytes"]))
    except OSError as error:
        raise Qwen25VerticalSliceError(f"cannot read q_proj document: {error}") from error
    # JSONL records are hashed before their line terminator is appended.
    if _sha256(raw.rstrip(b"\n")) != str(record["sha256"]):
        raise Qwen25VerticalSliceError("q_proj document SHA-256 mismatch")
    document = json.loads(raw)
    return composition, document


def _quantize_embedding_table(weight: np.ndarray, scale: float) -> bytes:
    if weight.shape != (QWEN25_VOCAB, QWEN25_HIDDEN):
        raise Qwen25VerticalSliceError(f"unexpected embedding shape {weight.shape}")
    output = np.empty(weight.shape, dtype=np.int8)
    for start in range(0, weight.shape[0], 2048):
        stop = min(start + 2048, weight.shape[0])
        block = np.asarray(weight[start:stop], dtype=np.float32)
        output[start:stop] = np.clip(np.rint(block / scale), -127, 127).astype(np.int8)
    return output.tobytes(order="C")


def _quantize_gamma(weight: np.ndarray) -> tuple[bytes, float, float]:
    values = np.asarray(weight, dtype=np.float32)
    if values.shape != (QWEN25_HIDDEN,) or not np.all(np.isfinite(values)):
        raise Qwen25VerticalSliceError("layer-0 RMSNorm gamma is invalid")
    scale = float(np.float32(max(float(np.max(np.abs(values))) / 127.0, 2.0**-24)))
    codes = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    error = float(np.max(np.abs(values - codes.astype(np.float32) * scale)))
    return codes.tobytes(), scale, error


def build_document(q_projection: Mapping[str, Any]) -> dict[str, Any]:
    """Connect fixed L1 allocations to an existing complete q_proj document."""

    source_ops = copy.deepcopy(list(q_projection.get("operations", [])))
    source_tensors = copy.deepcopy(dict(q_projection.get("tensors", {})))
    if not source_ops or source_ops[0].get("name") != "l0_q_proj_c0_896.activation_dma":
        raise Qwen25VerticalSliceError("q_proj document does not start with activation replay DMA")
    if int(source_tensors.get("activation_l1", {}).get("addr", -1)) != Q_PROJ_INPUT_L1:
        raise Qwen25VerticalSliceError("q_proj activation L1 binding changed")
    source_tensors.pop("activation_ddr", None)

    tensors: dict[str, Any] = {
        "full_token_index": {"addr": TOKEN_INDEX_L1, "space": "l1", "dtype": "int32"},
        "full_embedding_ddr": {
            "addr": 0,
            "space": "ddr",
            "base_select": "input",
            "dtype": "int8",
        },
        "full_embedding_l1": {
            "addr": EMBEDDING_L1,
            "space": "l1",
            "dtype": "int8",
            "region_bytes": QWEN25_HIDDEN,
        },
        "full_norm_gamma_ddr": {
            "addr": 0,
            "space": "ddr",
            "base_select": "output",
            "dtype": "int8",
            "region_bytes": QWEN25_HIDDEN + NORM_PARAMETER_BYTES,
        },
        "full_norm_gamma_l1": {
            "addr": NORM_GAMMA_L1,
            "space": "l1",
            "dtype": "int8",
            "region_bytes": QWEN25_HIDDEN + NORM_PARAMETER_BYTES,
        },
        "full_norm_params_l1": {
            "addr": NORM_PARAMS_L1,
            "space": "l1",
            "dtype": "int32",
            "region_bytes": NORM_PARAMETER_BYTES,
        },
    }
    collisions = set(tensors) & set(source_tensors)
    if collisions:
        raise Qwen25VerticalSliceError(f"tensor collision: {sorted(collisions)}")
    tensors.update(source_tensors)

    operations: list[dict[str, Any]] = []

    def append(name: str, engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operation: dict[str, Any] = {
            "name": name,
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
            "depends_on": [] if not operations else [operations[-1]["name"]],
        }
        operations.append(operation)

    append(
        "full.embedding.gather",
        "dma",
        "GATHER_ND",
        {
            "common": {"src0": "full_embedding_ddr", "aux0": "full_token_index", "dst": "full_embedding_l1"},
            "dma": {"block_count": 1, "block_bytes": QWEN25_HIDDEN},
        },
    )
    append(
        "full.layer0.input_norm.parameters",
        "dma",
        "COPY_1D",
        {
            "common": {"src0": "full_norm_gamma_ddr", "dst": "full_norm_gamma_l1"},
            "dma": {"shape": [QWEN25_HIDDEN + NORM_PARAMETER_BYTES], "count": QWEN25_HIDDEN + NORM_PARAMETER_BYTES},
        },
    )
    roles = ["reduce0_partial"] * 3 + ["reduce0_final"] + ["output_partial"] * 3 + ["output_final"]
    for phase, role in enumerate(roles):
        start = (phase % 4) * 256
        length = min(256, QWEN25_HIDDEN - start)
        append(
            f"full.layer0.input_norm.{phase}",
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {"addr": EMBEDDING_L1 + start, "space": "l1", "dtype": "int8"},
                    "src1": {"addr": NORM_GAMMA_L1 + start, "space": "l1", "dtype": "int8"},
                    "dst": {"addr": Q_PROJ_INPUT_L1 + start, "space": "l1", "dtype": "int8"},
                    "quant_params": "full_norm_params_l1",
                },
                "complex": {"rows": 1, "length": length, "function": "rmsnorm", "slice_role": role},
            },
        )

    removed = str(source_ops[0]["name"])
    terminal = operations[-1]["name"]
    for operation in source_ops[1:]:
        dependencies = [terminal if value == removed else value for value in operation.get("depends_on", [])]
        operation["depends_on"] = dependencies
        operation.pop("command_id", None)
        operations.append(operation)

    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "axi_addr_bits": 40,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "qwen25_activation_replay_free_vertical_slice",
            "coverage": ["embedding_lookup", "layer_0_input_rmsnorm", "layer_0_q_proj"],
            "next_missing_operator": "layer_0_k_proj",
            "whole_token_executable": False,
            "activation_replay": False,
            "runtime_cpu_scalar_bytes_per_token": 4,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "runtime_cpu_float_math": False,
            "token_id_l1_addr": TOKEN_INDEX_L1,
            "q_proj_output_l1_addr": Q_PROJ_OUTPUT_L1,
        },
    }


def produce(
    checkpoint: Path,
    calibration_path: Path,
    composition_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    calibration = _read_json(calibration_path)
    composition, q_document = _load_first_segment(composition_dir)
    embedding_scale = _calibration_scale(calibration, "model.embed_tokens.output")
    norm_output_scale = _calibration_scale(calibration, "model.layers.0.input_layernorm.output")
    q_input_scale = _calibration_scale(calibration, "model.layers.0.self_attn.q_proj.input")
    if norm_output_scale != q_input_scale:
        raise Qwen25VerticalSliceError("RMSNorm producer scale does not equal q_proj consumer scale")
    linear = composition["linears"][0]
    if float(linear["activation_scale"]) != q_input_scale:
        raise Qwen25VerticalSliceError("composition q_proj scale does not match calibration")
    config = _read_json(checkpoint / "config.json")
    if int(config.get("hidden_size", -1)) != QWEN25_HIDDEN or int(config.get("vocab_size", -1)) != QWEN25_VOCAB:
        raise Qwen25VerticalSliceError("checkpoint is not Qwen2.5-0.5B")
    epsilon = float(config.get("rms_norm_eps", 0.0))
    if epsilon <= 0.0:
        raise Qwen25VerticalSliceError("checkpoint has no RMSNorm epsilon")

    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding_image = _quantize_embedding_table(handle.get_tensor("model.embed_tokens.weight"), embedding_scale)
        gamma_image, gamma_scale, gamma_error = _quantize_gamma(handle.get_tensor("model.layers.0.input_layernorm.weight"))
    qnorm = integer_requant.prepare_qnorm_parameters(
        embedding_scale, 0, gamma_scale, 0, norm_output_scale, 0, "int8", epsilon=epsilon
    ).pack()
    constants_image = gamma_image + qnorm
    if len(constants_image) != QWEN25_HIDDEN + NORM_PARAMETER_BYTES:
        raise AssertionError("unexpected constants image size")
    document = build_document(q_document)
    compiled, command_image = npu_assembler.compile_document(document)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "commands": ("vertical.cmd128.bin", command_image),
        "embedding": ("embedding.fixed_i8.bin", embedding_image),
        "constants": ("layer0_input_norm.fixed.bin", constants_image),
        "document": ("vertical.npuasm.json", (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()),
    }
    records: dict[str, Any] = {}
    for name, (filename, payload) in artifacts.items():
        destination = output_dir / filename
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
        records[name] = {"file": filename, "bytes": len(payload), "sha256": _sha256(payload)}
    first_segment = composition["segments"][0]
    prompt = calibration.get("prompt", {})
    prompt_ids = prompt.get("token_ids", []) if isinstance(prompt, Mapping) else []
    validation_target = {
        "prompt_text": str(prompt.get("text", "")) if isinstance(prompt, Mapping) else "",
        "position": len(prompt_ids) - 1,
        "token_id": int(prompt_ids[-1]) if prompt_ids else -1,
    }
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "format_version": 1,
        "whole_token_executable": False,
        "fail_closed_at": "layer_0_k_proj",
        "coverage": ["embedding_lookup", "layer_0_input_rmsnorm", "layer_0_q_proj"],
        "activation_replay": False,
        "host_dynamic_quantization": False,
        "validation_target": validation_target,
        "runtime": {
            "cpu_scalar_bytes_per_token": 4,
            "cpu_large_tensor_bytes_per_token": 0,
            "cpu_float_math": False,
            "token_id_l1_addr": TOKEN_INDEX_L1,
            "q_proj_output_l1_addr": Q_PROJ_OUTPUT_L1,
            "command_count": len(compiled),
            "global_base_selectors": {"embedding": 1, "q_proj_weights": 2, "q_proj_parameters": 3, "norm_constants": 4},
        },
        "fixed_quantization_profile": {
            "embedding_scale": embedding_scale,
            "embedding_zero_point": 0,
            "norm_gamma_scale": gamma_scale,
            "norm_output_scale": norm_output_scale,
            "norm_output_zero_point": 0,
            "epsilon": epsilon,
            "gamma_max_abs_error": gamma_error,
        },
        "artifacts": records,
        "external_ranges": {
            "q_proj_weights": {"file": "weights.w4.bin", **first_segment["weight_image"]},
            "q_proj_parameters": {"file": "parameters.mqr1_bias_i32.bin", **first_segment["parameter_image"]},
        },
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (output_dir / "manifest.json").write_bytes(manifest_raw)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = produce(args.checkpoint, args.calibration, args.composition, args.output)
    print(json.dumps({"format": manifest["format"], "coverage": manifest["coverage"], "whole_token_executable": False, "commands": manifest["runtime"]["command_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
