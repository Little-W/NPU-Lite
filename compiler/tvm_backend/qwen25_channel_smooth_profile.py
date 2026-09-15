#!/usr/bin/env python3
"""Build a per-channel SmoothQuant profile for Qwen2.5 AWQ.

The calibration input supplies per-channel activation maxima.  Each factor is
folded into the preceding RMSNorm gamma and the corresponding input channel of
all consumer weights.  The transformed weights are requantized to the native
AWQ group-128 W4 format by the package exporter.  This reduces activation
outliers seen by the runtime per-token A8 quantizer without carrying a scale
for every multiply at runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm


FORMAT = "transformer_npu.qwen25_awq_channel_smooth.v1"


class ChannelSmoothError(RuntimeError):
    """The calibration/checkpoint cannot produce a valid smooth profile."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _channel_amax(
    calibration: dict[str, Any], names: Sequence[str]
) -> np.ndarray:
    """Return the union range observed at equivalent Linear inputs.

    The calibration schema records channel statistics on each quantized
    Linear input rather than on the preceding RMSNorm output.  Q/K/V and
    gate/up share their producer, so the elementwise maximum is the safe
    range for the single smoothing transform folded into that producer.
    """
    results: list[np.ndarray] = []
    for name in names:
        matches = [
            item
            for item in calibration.get("tensors", [])
            if isinstance(item, dict) and item.get("name") == name
        ]
        if len(matches) != 1:
            raise ChannelSmoothError(f"calibration must contain exactly one {name}")
        channel = matches[0].get("channel_statistics")
        values = channel.get("absolute_maximum") if isinstance(channel, dict) else None
        result = np.asarray(values, dtype=np.float64)
        if result.ndim != 1 or result.size == 0 or not np.all(np.isfinite(result)):
            raise ChannelSmoothError(f"{name} has no finite per-channel maxima")
        results.append(np.maximum(result, np.finfo(np.float32).tiny))
    if not results or any(item.shape != results[0].shape for item in results):
        raise ChannelSmoothError("equivalent Linear inputs have inconsistent channels")
    return np.maximum.reduce(results)


def _weight_channel_amax(weights: Sequence[Any]) -> np.ndarray:
    if not weights:
        raise ChannelSmoothError("a smoothing boundary has no consumer weights")
    input_channels = weights[0].k
    group_size = weights[0].group_size
    if any(
        item.k != input_channels or item.group_size != group_size
        for item in weights
    ):
        raise ChannelSmoothError("consumer AWQ input channels are inconsistent")
    result = np.zeros(input_channels, dtype=np.float64)
    for item in weights:
        signed = item.codes.astype(np.float64) - item.zero_points.repeat(
            group_size, axis=0
        )[: item.k]
        dense = signed * item.scales.repeat(group_size, axis=0)[: item.k]
        result = np.maximum(result, np.max(np.abs(dense), axis=1))
    return np.maximum(result, np.finfo(np.float32).tiny)


def channel_smooth_factors(
    activation_channel_amax: np.ndarray,
    weight_channel_amax: np.ndarray,
    *,
    alpha: float,
    maximum_factor: float,
) -> tuple[np.ndarray, dict[str, float]]:
    activation = np.asarray(activation_channel_amax, dtype=np.float64)
    weight = np.asarray(weight_channel_amax, dtype=np.float64)
    if (
        activation.ndim != 1
        or weight.ndim != 1
        or activation.shape != weight.shape
        or not 0.0 <= alpha <= 1.0
        or maximum_factor < 1.0
        or not np.all(np.isfinite(activation))
        or not np.all(activation > 0.0)
        or not np.all(np.isfinite(weight))
        or not np.all(weight > 0.0)
    ):
        raise ChannelSmoothError("invalid channel smoothing inputs")
    raw = np.power(activation, alpha) / np.power(weight, 1.0 - alpha)
    raw /= math.exp(float(np.mean(np.log(raw))))
    factors = np.clip(raw, 1.0 / maximum_factor, maximum_factor)
    before = float(np.max(activation) / np.median(activation))
    smoothed = activation / factors
    after = float(np.max(smoothed) / np.median(smoothed))
    return factors.astype(np.float32), {
        "activation_absolute_maximum_before": float(np.max(activation)),
        "activation_absolute_maximum_after": float(np.max(smoothed)),
        "activation_max_over_median_before": before,
        "activation_max_over_median_after": after,
        "factor_min": float(np.min(factors)),
        "factor_max": float(np.max(factors)),
    }


def build_profile(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise ChannelSmoothError("safetensors is required") from error
    checkpoint = args.checkpoint.resolve()
    model_path = checkpoint / "model.safetensors"
    config_path = checkpoint / "config.json"
    calibration_path = args.calibration.resolve()
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quant = config.get("quantization_config", {})
    group_size = int(quant.get("group_size", 0))
    layers = int(config.get("num_hidden_layers", 0))
    hidden = int(config.get("hidden_size", 0))
    if group_size <= 0 or layers <= 0 or hidden <= 0:
        raise ChannelSmoothError("checkpoint has invalid AWQ geometry")
    method = calibration.get("method")
    headroom = float(method.get("headroom", 1.0)) if isinstance(method, dict) else 1.0
    if not math.isfinite(headroom) or headroom < 1.0:
        raise ChannelSmoothError("calibration headroom must be finite and at least one")

    def read_awq(handle: Any, prefix: str) -> Any:
        return unpack_awq_gemm(
            handle.get_tensor(prefix + ".qweight").cpu().numpy(),
            handle.get_tensor(prefix + ".qzeros").cpu().numpy(),
            handle.get_tensor(prefix + ".scales").cpu().numpy(),
            group_size=group_size,
        )

    rows: list[dict[str, Any]] = []
    with safe_open(model_path, framework="pt", device="cpu") as handle:
        for layer in range(layers):
            root = f"model.layers.{layer}"
            boundaries = []
            for role, norm, projections in (
                (
                    "attention_input",
                    "input_layernorm",
                    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                ),
                (
                    "mlp_input",
                    "post_attention_layernorm",
                    ("mlp.gate_proj", "mlp.up_proj"),
                ),
            ):
                activation = _channel_amax(
                    calibration,
                    [f"{root}.{name}.input" for name in projections],
                )
                if activation.size != hidden:
                    raise ChannelSmoothError(
                        f"{root}.{norm}.output channel count is not {hidden}"
                    )
                consumers = [read_awq(handle, f"{root}.{name}") for name in projections]
                factors, metrics = channel_smooth_factors(
                    activation,
                    _weight_channel_amax(consumers),
                    alpha=args.alpha,
                    maximum_factor=args.maximum_factor,
                )
                metrics["symmetric_int8_scale_after"] = (
                    metrics["activation_absolute_maximum_after"]
                    * headroom
                    / 127.0
                )
                boundaries.append(
                    {
                        "role": role,
                        "norm_weight": f"{root}.{norm}.weight",
                        "consumer_weights": [f"{root}.{name}.weight" for name in projections],
                        "factors": [float(value) for value in factors],
                        "metrics": metrics,
                    }
                )
            rows.append({"layer": layer, "boundaries": boundaries})
    return {
        "format": FORMAT,
        "algorithm": {
            "name": "awq_channel_requant_smoothquant",
            "alpha": args.alpha,
            "maximum_factor": args.maximum_factor,
            "activation_statistic": "per_channel_absolute_maximum",
            "runtime_activation_quantization": "symmetric_dynamic_per_token_int8",
            "fold": "norm_gamma_divide_and_requantized_weight_channel_multiply",
        },
        "model": {
            "checkpoint": str(checkpoint),
            "config_sha256": _sha256(config_path),
            "model_sha256": _sha256(model_path),
            "hidden_size": hidden,
            "layers": layers,
            "group_size": group_size,
        },
        "calibration": {
            "path": str(calibration_path),
            "sha256": _sha256(calibration_path),
            "content_sha256": calibration.get("calibration_sha256"),
        },
        "layers": rows,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--maximum-factor", type=float, default=8.0)
    args = parser.parse_args(argv)
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0,1]")
    if args.maximum_factor < 1.0:
        parser.error("--maximum-factor must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        document = build_profile(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as stream:
            stream.write(rendered)
            temporary = Path(stream.name)
        temporary.replace(args.output)
        print(
            f"QWEN25_CHANNEL_SMOOTH_PROFILE_PASS layers={len(document['layers'])} "
            f"alpha={args.alpha} output={args.output}"
        )
        return 0
    except (ChannelSmoothError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"qwen25_channel_smooth_profile.py: {error}", file=__import__('sys').stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
