#!/usr/bin/env python3
"""Compare calibration Matrix features with the actual quantized CPU Matrix ABI.

The checker feeds one deterministic chat prefix through ``qwen25_chat`` with
``QWEN_CPU_DIAGNOSTIC_DIR`` enabled.  It then replays every layer's Q/K/V/O
and gate/up/down Linear using the exact token-dynamic W4A8 contract in
``qwen25_matrix_abi_contract``.  This is a hard prerequisite for using a
surrogate reconstruction loss: a scale profile is rejected if its feature
operator does not equal the deployed CPU Matrix arithmetic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
for _path in (_ROOT, _ROOT / "compiler" / "traditional", _ROOT / "compiler" / "tvm_backend"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from compiler.examples.qwen3_int8.export_awq_cpu_package import (
    _channel_smooth_maps,
    _output_reconstruction_scales,
    _requantize_smoothed_awq,
)
from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
from compiler.tvm_backend.qwen25_matrix_abi_contract import (
    MatrixAbiContractError,
    token_dynamic_w4a8_matrix,
)


class MatrixAbiCheckError(RuntimeError):
    """The C++ runtime dump or its expected Matrix replay is invalid."""


ROLES: tuple[tuple[str, str, str, str], ...] = (
    ("self_attn.q_proj", "input_norm", "q_pre_rope", "q"),
    ("self_attn.k_proj", "input_norm", "k_pre_rope", "k"),
    ("self_attn.v_proj", "input_norm", "v_projection", "v"),
    ("self_attn.o_proj", "attention_context", "o_projection", "o"),
    ("mlp.gate_proj", "post_attention_norm", "gate_projection", "gate"),
    ("mlp.up_proj", "post_attention_norm", "up_projection", "up"),
    ("mlp.down_proj", "swiglu", "down_projection", "down"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor(path: Path, stage: str, layer: int) -> np.ndarray:
    candidates = sorted(path.glob(f"{stage}_position0_rows1_layer{layer}.f32"))
    if len(candidates) != 1:
        raise MatrixAbiCheckError(
            f"expected one position-0 dump for {stage}, layer {layer}; got {len(candidates)}"
        )
    values = np.fromfile(candidates[0], dtype="<f4")
    if values.size == 0:
        raise MatrixAbiCheckError(f"empty diagnostic dump: {candidates[0]}")
    return values.reshape(1, -1)


def _run_runtime(args: argparse.Namespace) -> None:
    if args.dump_dir.exists():
        shutil.rmtree(args.dump_dir)
    args.dump_dir.mkdir(parents=True)
    environment = dict(os.environ)
    environment["QWEN_CPU_DIAGNOSTIC_DIR"] = str(args.dump_dir)
    command = [
        str(args.chat), "--package", str(args.package), "--backend", "cpu",
        "--model-label", "Qwen2.5-matrix-abi-check", "--require-awq",
        "--max-new-tokens", "1", "--max-context-tokens", "64",
    ]
    completed = subprocess.run(
        command, input=args.prompt + "\n/exit\n", text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise MatrixAbiCheckError(
            "qwen25_chat failed while creating ABI dumps:\n" + completed.stderr[-4000:]
        )


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-reconstruction-profile", type=Path, required=True)
    parser.add_argument("--channel-smooth-profile", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="你好")
    parser.add_argument(
        "--maximum-output-codes", type=float, default=1.0,
        help="largest permitted mismatch in final dynamic-INT16 output codes",
    )
    parser.add_argument("--skip-runtime", action="store_true")
    args = parser.parse_args(argv)
    if args.maximum_output_codes < 0.0:
        parser.error("--maximum-output-codes must be non-negative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    for label, path in (("chat", args.chat), ("package", args.package),
                        ("checkpoint", args.checkpoint),
                        ("profile", args.output_reconstruction_profile),
                        ("smooth profile", args.channel_smooth_profile)):
        if not path.exists():
            raise MatrixAbiCheckError(f"{label} does not exist: {path}")
    if not args.skip_runtime:
        _run_runtime(args)
    config = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    quantization = config.get("quantization_config", {})
    group_size = int(quantization.get("group_size", 0))
    layers = int(config.get("num_hidden_layers", 0))
    if group_size <= 0 or layers <= 0:
        raise MatrixAbiCheckError("AWQ checkpoint geometry is invalid")
    _, smooth_weights, _ = _channel_smooth_maps(
        args.channel_smooth_profile, layers=layers,
        hidden_size=int(config.get("hidden_size", 0)), group_size=group_size,
    )
    reconstructed, clipping = _output_reconstruction_scales(
        args.output_reconstruction_profile, layers=layers, group_size=group_size,
        channel_smooth_profile=args.channel_smooth_profile,
    )
    model_path = args.checkpoint / "model.safetensors"
    checks: list[dict[str, Any]] = []
    from safetensors import safe_open
    with safe_open(model_path, framework="pt", device="cpu") as handle:
        keys = frozenset(handle.keys())
        for layer in range(layers):
            prefix = f"model.layers.{layer}."
            for projection, input_stage, output_stage, role in ROLES:
                weight_name = prefix + projection + ".weight"
                tensor_prefix = weight_name.removesuffix(".weight")
                source = _tensor(args.dump_dir, input_stage, layer)
                observed = _tensor(args.dump_dir, output_stage, layer)
                weights = unpack_awq_gemm(
                    handle.get_tensor(tensor_prefix + ".qweight").cpu().numpy(),
                    handle.get_tensor(tensor_prefix + ".qzeros").cpu().numpy(),
                    handle.get_tensor(tensor_prefix + ".scales").cpu().numpy(),
                    group_size=group_size,
                )
                factors = smooth_weights.get(weight_name)
                if factors is not None:
                    weights = _requantize_smoothed_awq(weights, factors)
                bias_name = tensor_prefix + ".bias"
                bias = (
                    handle.get_tensor(bias_name).cpu().numpy().astype(np.float32)
                    if bias_name in keys else None
                )
                expected, trace = token_dynamic_w4a8_matrix(
                    source, weights.codes, weights.zero_points,
                    reconstructed.get(weight_name, weights.scales),
                    group_size=group_size,
                    clipping_ratio=clipping.get(weight_name, 1.0), bias=bias,
                )
                if expected.shape != observed.shape:
                    raise MatrixAbiCheckError(
                        f"{weight_name} output shape {observed.shape} != expected {expected.shape}"
                    )
                difference = expected - observed
                max_abs = float(np.max(np.abs(difference)))
                denominator = max(float(np.linalg.norm(observed)), np.finfo(np.float32).tiny)
                output_code_error = max_abs / max(float(trace.output_scales[0]), np.finfo(np.float32).tiny)
                checks.append({
                    "weight": weight_name,
                    "role": role,
                    "max_absolute_error": max_abs,
                    "max_output_code_error": output_code_error,
                    "relative_l2": float(np.linalg.norm(difference) / denominator),
                    "exact_float32": bool(np.array_equal(expected, observed)),
                    "activation_scale": float(trace.activation_scales[0]),
                    "output_scale": float(trace.output_scales[0]),
                })
    report = {
        "format": "transformer_npu.qwen25_matrix_abi_check.v1",
        "package": str(args.package.resolve()),
        "package_sha256": _sha256(args.package),
        "profile": str(args.output_reconstruction_profile.resolve()),
        "profile_sha256": _sha256(args.output_reconstruction_profile),
        "prompt": args.prompt,
        "position": 0,
        "matrix_contract": "token_dynamic_a8 + q31_common_shift + dynamic_int16_output",
        "maximum_output_code_error_limit": args.maximum_output_codes,
        "checks": checks,
        "passed": all(
            item["max_output_code_error"] <= args.maximum_output_codes
            for item in checks
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"], "linears": len(checks),
        "max_absolute_error": max(item["max_absolute_error"] for item in checks),
        "max_output_code_error": max(item["max_output_code_error"] for item in checks),
    }, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (MatrixAbiCheckError, MatrixAbiContractError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"qwen25_matrix_abi_check.py: {error}", file=sys.stderr)
        raise SystemExit(1)
