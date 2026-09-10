#!/usr/bin/env python3
"""Run and numerically validate a real Qwen2.5 static vertical slice."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compiler.tvm_backend.awq_w4a8_lowering import load_awq_gemm_safetensors
from compiler.tvm_backend.qwen25_static_vertical_slice import FORMAT, QWEN25_HIDDEN
from compiler.traditional import integer_requant


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def _metrics(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    difference = actual - expected
    return {
        "cosine": _cosine(actual, expected),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
    }


def _verified_artifact(directory: Path, record: dict) -> Path:
    path = directory / str(record["file"])
    raw = path.read_bytes()
    if len(raw) != int(record["bytes"]) or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"artifact verification failed: {path}")
    return path


def validate(
    artifact_dir: Path,
    checkpoint: Path,
    composition_dir: Path,
    cmodel_library: Path,
) -> dict:
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("whole_token_executable") is not False:
        raise ValueError("input is not a fail-closed Qwen2.5 vertical slice")
    required_coverage = {
        "layer_0_attention_o_proj",
        "layer_0_attention_residual",
    }
    if not required_coverage.issubset(set(manifest.get("coverage", []))):
        raise ValueError("vertical slice predates the o_proj/residual numeric gate")
    command = _verified_artifact(artifact_dir, manifest["artifacts"]["commands"])
    embedding = _verified_artifact(artifact_dir, manifest["artifacts"]["embedding"])
    constants = _verified_artifact(artifact_dir, manifest["artifacts"]["constants"])
    composition = json.loads((composition_dir / "composition.json").read_text(encoding="utf-8"))
    weight_record = manifest["external_ranges"]["projection_weights"]
    token_id = int(manifest["validation_target"]["token_id"])
    if token_id < 0:
        raise ValueError("manifest has no validation token")

    with tempfile.TemporaryDirectory(dir=ROOT / ".work/tmp") as temporary_name:
        temporary = Path(temporary_name)
        weight_path = temporary / "q_proj.weights.bin"
        norm_path = temporary / "norm.i8.bin"
        q_path = temporary / "q_proj.i16.bin"
        k_path = temporary / "k_proj.i16.bin"
        v_path = temporary / "v_proj.i16.bin"
        q_rope_path = temporary / "q_rope.i16.bin"
        k_rope_path = temporary / "k_rope.i16.bin"
        kv_pair_path = temporary / "kv_pair.i16.bin"
        attention_score_path = temporary / "attention_score.i16.bin"
        attention_probability_path = temporary / "attention_probability.i16.bin"
        attention_context_path = temporary / "attention_context.i8.bin"
        o_proj_path = temporary / "o_proj.i16.bin"
        o_proj_int8_path = temporary / "o_proj.i8.bin"
        residual_path = temporary / "post_attention_residual.i8.bin"
        runner = temporary / "runner"
        with (composition_dir / "weights.w4.bin").open("rb") as source:
            source.seek(int(weight_record["offset"]))
            weight_path.write_bytes(source.read(int(weight_record["size_bytes"])))
        subprocess.run(
            [
                "cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wpedantic",
                "-Icmodel/include", "compiler/tests/qwen25_static_vertical_cmodel_runner.c",
                str(cmodel_library), "-lm", "-o", str(runner),
            ],
            cwd=ROOT,
            check=True,
        )
        completed = subprocess.run(
            [
                str(runner), str(command), str(embedding), str(weight_path),
                str(constants), str(token_id), str(norm_path), str(q_path),
                str(k_path), str(v_path), str(q_rope_path), str(k_rope_path),
                str(kv_pair_path), str(attention_score_path),
                str(attention_probability_path), str(attention_context_path),
                str(o_proj_path), str(o_proj_int8_path), str(residual_path),
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise ValueError(
                "vertical-slice CModel failed: "
                + completed.stderr.strip()
            )
        actual_norm = np.fromfile(norm_path, dtype=np.int8).astype(np.float32)
        actual_q = np.fromfile(q_path, dtype="<i2").astype(np.float32)
        actual_k = np.fromfile(k_path, dtype="<i2").astype(np.float32)
        actual_v = np.fromfile(v_path, dtype="<i2").astype(np.float32)
        actual_q_rope = np.fromfile(q_rope_path, dtype="<i2").astype(np.float32)
        actual_k_rope = np.fromfile(k_rope_path, dtype="<i2").astype(np.float32)
        kv_pair = np.fromfile(kv_pair_path, dtype="<i2")
        attention_scores = np.fromfile(
            attention_score_path, dtype="<i2"
        ).reshape(14, 32)[:, 0].astype(np.float32)
        attention_probabilities = np.fromfile(
            attention_probability_path, dtype="<i2"
        ).reshape(14, 32)[:, 0].astype(np.float32)
        attention_context = np.fromfile(
            attention_context_path, dtype=np.int8
        ).astype(np.float32)
        actual_o_proj_codes = np.fromfile(o_proj_path, dtype="<i2")
        actual_o_proj_int8 = np.fromfile(o_proj_int8_path, dtype=np.int8)
        actual_residual = np.fromfile(residual_path, dtype=np.int8)

    profile = manifest["fixed_quantization_profile"]
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding_row = np.asarray(handle.get_tensor("model.embed_tokens.weight")[token_id], dtype=np.float32)
        gamma = np.asarray(handle.get_tensor("model.layers.0.input_layernorm.weight"), dtype=np.float32)
    expected_norm = embedding_row / np.sqrt(
        np.mean(embedding_row * embedding_row, dtype=np.float32) + np.float32(profile["epsilon"])
    ) * gamma
    actual_norm *= np.float32(profile["norm_output_scale"])
    actual_outputs = (actual_q, actual_k, actual_v)
    projection_metrics: dict[str, dict[str, float]] = {}
    expected_outputs: dict[str, np.ndarray] = {}
    for index, projection_name in enumerate(("q_proj", "k_proj", "v_proj")):
        tensor_name = f"model.layers.0.self_attn.{projection_name}"
        weights = load_awq_gemm_safetensors(checkpoint, tensor_name, group_size=128)
        dense = np.empty((weights.k, weights.n), dtype=np.float32)
        for group in range(weights.group_count):
            start = group * weights.group_size
            stop = min(start + weights.group_size, weights.k)
            dense[start:stop] = (
                weights.codes[start:stop].astype(np.float32)
                - weights.zero_points[group].astype(np.float32)
            ) * weights.scales[group].astype(np.float32)
        with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
            bias = np.asarray(handle.get_tensor(tensor_name + ".bias"), dtype=np.float32)
        expected = expected_norm @ dense + bias
        expected_outputs[projection_name] = expected
        actual = actual_outputs[index] * np.float32(
            composition["linears"][index]["output_scale"]
        )
        projection_metrics[projection_name] = _metrics(actual, expected)

    def rotate(values: np.ndarray, heads: int) -> np.ndarray:
        result = values.reshape(heads, 64).copy()
        half = 32
        pair = np.arange(half, dtype=np.float64)
        angle = float(manifest["runtime"]["fixed_position"]) * (
            float(profile["rope_theta"]) ** (-2.0 * pair / 64.0)
        )
        cosine = np.cos(angle).astype(np.float32)
        sine = np.sin(angle).astype(np.float32)
        left = result[:, :half].copy()
        right = result[:, half:].copy()
        result[:, :half] = left * cosine - right * sine
        result[:, half:] = right * cosine + left * sine
        return result.reshape(-1)

    q_scale = np.float32(composition["linears"][0]["output_scale"])
    k_scale = np.float32(composition["linears"][1]["output_scale"])
    v_scale = np.float32(composition["linears"][2]["output_scale"])
    rope_metrics = {
        "q_rope": _metrics(actual_q_rope * q_scale, rotate(expected_outputs["q_proj"], 14)),
        "k_rope": _metrics(actual_k_rope * k_scale, rotate(expected_outputs["k_proj"], 2)),
    }
    raw_k_rope = actual_k_rope.astype(np.int16)
    raw_v = actual_v.astype(np.int16)
    if not np.array_equal(kv_pair[:128], raw_k_rope) or not np.array_equal(
        kv_pair[128:], raw_v
    ):
        raise ValueError("KV ring does not contain exact K-RoPE/V projection codes")
    attention_profile = profile["position_zero_attention"]
    q_heads = actual_q_rope.reshape(14, 64) * q_scale
    k_heads = actual_k_rope.reshape(2, 64) * k_scale
    expected_scores = np.empty(14, dtype=np.float32)
    for query_head in range(14):
        expected_scores[query_head] = np.dot(
            q_heads[query_head], k_heads[query_head // 7]
        ) / np.sqrt(np.float32(64.0))
    score_metrics = _metrics(
        attention_scores * np.float32(attention_profile["score_scale"]),
        expected_scores,
    )
    probability_values = attention_probabilities * np.float32(
        attention_profile["probability_scale"]
    )
    # Position zero has a one-element softmax, so PV must reproduce the
    # quantized V codes exactly (modulo the programmed output requantizer).
    # Compare against that hardware-visible tensor; V-vs-float error is
    # already covered independently by the projection metric above.
    expected_context = np.repeat(
        (actual_v.reshape(2, 64) * v_scale), 7, axis=0
    ).reshape(-1)
    context_metrics = _metrics(
        attention_context * np.float32(attention_profile["context_output_scale"]),
        expected_context,
    )
    o_proj_name = "model.layers.0.self_attn.o_proj"
    o_weights = load_awq_gemm_safetensors(
        checkpoint, o_proj_name, group_size=128
    )
    o_dense = np.empty((o_weights.k, o_weights.n), dtype=np.float32)
    for group in range(o_weights.group_count):
        start = group * o_weights.group_size
        stop = min(start + o_weights.group_size, o_weights.k)
        o_dense[start:stop] = (
            o_weights.codes[start:stop].astype(np.float32)
            - o_weights.zero_points[group].astype(np.float32)
        ) * o_weights.scales[group].astype(np.float32)
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        bias_name = o_proj_name + ".bias"
        o_bias = (
            np.asarray(handle.get_tensor(bias_name), dtype=np.float32)
            if bias_name in handle.keys()
            else np.zeros(QWEN25_HIDDEN, dtype=np.float32)
        )
    hardware_context = attention_context * np.float32(
        attention_profile["context_output_scale"]
    )
    expected_o_proj = hardware_context @ o_dense + o_bias
    raw_o_scale = np.float32(attention_profile["o_proj_raw_output_scale"])
    o_proj_metrics = _metrics(
        actual_o_proj_codes.astype(np.float32) * raw_o_scale,
        expected_o_proj,
    )
    o_requant_params = integer_requant.prepare_qrequant_parameters(
        float(raw_o_scale),
        float(attention_profile["o_proj_output_scale"]),
        0,
        "int8",
    )
    expected_o_proj_int8 = np.asarray(
        [
            integer_requant.reference_qrequant(int(value), o_requant_params)
            for value in actual_o_proj_codes
        ],
        dtype=np.int8,
    )
    if not np.array_equal(actual_o_proj_int8, expected_o_proj_int8):
        mismatch = int(np.flatnonzero(actual_o_proj_int8 != expected_o_proj_int8)[0])
        raise ValueError(
            "o_proj requant differs from integer reference at "
            f"{mismatch}: actual={int(actual_o_proj_int8[mismatch])} "
            f"expected={int(expected_o_proj_int8[mismatch])}"
        )
    residual_params = integer_requant.prepare_qadd_parameters(
        float(attention_profile["residual_input_scale"]),
        0,
        float(attention_profile["o_proj_output_scale"]),
        0,
        float(attention_profile["residual_output_scale"]),
        0,
        "int8",
    )
    embedding_codes = np.rint(
        embedding_row / np.float32(attention_profile["residual_input_scale"])
    )
    embedding_codes = np.clip(embedding_codes, -127, 127).astype(np.int8)
    expected_residual_codes = np.asarray(
        [
            integer_requant.reference_qadd(int(left), int(right), residual_params)
            for left, right in zip(
                embedding_codes, actual_o_proj_int8, strict=True
            )
        ],
        dtype=np.int8,
    )
    if not np.array_equal(actual_residual, expected_residual_codes):
        mismatch = int(np.flatnonzero(actual_residual != expected_residual_codes)[0])
        raise ValueError(
            "attention residual differs from integer reference at "
            f"{mismatch}: actual={int(actual_residual[mismatch])} "
            f"expected={int(expected_residual_codes[mismatch])}"
        )
    expected_residual_hardware = (
        embedding_codes.astype(np.float32)
        * np.float32(attention_profile["residual_input_scale"])
        + actual_o_proj_int8.astype(np.float32)
        * np.float32(attention_profile["o_proj_output_scale"])
    )
    residual_metrics = _metrics(
        actual_residual.astype(np.float32)
        * np.float32(attention_profile["residual_output_scale"]),
        expected_residual_hardware,
    )
    residual_float_metrics = _metrics(
        actual_residual.astype(np.float32)
        * np.float32(attention_profile["residual_output_scale"]),
        embedding_row + expected_o_proj,
    )
    norm_metrics = _metrics(actual_norm, expected_norm)
    if (
        norm_metrics["cosine"] < 0.999
        or any(
            metrics["cosine"] < 0.9995
            for metrics in projection_metrics.values()
        )
        or any(metrics["cosine"] < 0.9995 for metrics in rope_metrics.values())
        or score_metrics["cosine"] < 0.999
        or float(np.max(np.abs(probability_values - 1.0))) > 1.0e-3
        or context_metrics["cosine"] < 0.999
        or o_proj_metrics["cosine"] < 0.9995
        or residual_metrics["cosine"] < 0.99
        or residual_float_metrics["cosine"] < 0.98
    ):
        raise ValueError(
            f"numeric gate failed: norm={norm_metrics}, projections={projection_metrics}, "
            f"scores={score_metrics}, actual_scores={attention_scores.tolist()}, "
            f"expected_scores={expected_scores.tolist()}, "
            f"probability={probability_values.tolist()}, "
            f"context={context_metrics}, o_proj={o_proj_metrics}, "
            f"residual={residual_metrics}, residual_float={residual_float_metrics}"
        )
    return {
        "status": "QWEN25_STATIC_VERTICAL_NUMERIC_PASS",
        "validation_target": manifest["validation_target"],
        "coverage": manifest["coverage"],
        "fail_closed_at": manifest["fail_closed_at"],
        "norm": norm_metrics,
        "projections": projection_metrics,
        "rope": rope_metrics,
        "attention_scores": score_metrics,
        "attention_probability_max_abs_error": float(
            np.max(np.abs(probability_values - 1.0))
        ),
        "attention_context": context_metrics,
        "attention_o_proj": o_proj_metrics,
        "attention_o_proj_requant_exact": True,
        "attention_residual": residual_metrics,
        "attention_residual_vs_float": residual_float_metrics,
        "attention_residual_integer_exact": True,
        "kv_ring_exact_codes": True,
        "cmodel": completed.stdout.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--cmodel-library", type=Path, default=ROOT / "cmodel/build/libnpu_cmodel.a")
    args = parser.parse_args()
    print(json.dumps(validate(args.artifact, args.checkpoint, args.composition, args.cmodel_library), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
