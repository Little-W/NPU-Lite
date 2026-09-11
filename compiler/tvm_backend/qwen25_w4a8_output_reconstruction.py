#!/usr/bin/env python3
"""Refit fixed AWQ W4 group scales against real dynamic-A8 Linear outputs.

The tool preserves every AWQ nibble, affine zero point and group boundary.  It
captures selected Qwen2.5 Linear inputs/outputs from the dequantized AWQ
teacher, recreates the deployed symmetric per-token A8 group partials, and
uses a small ridge solve per output channel to refit only the group scales.
The resulting NPZ is consumed by ``export_awq_cpu_package.py`` before direct
INT4 packing, so the deployed Matrix layout and W4 storage ABI do not change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
from compiler.tvm_backend.qwen25_w4a8_calibration import (
    chat_template_token_ids,
    normalize_calibration_corpus,
)
from compiler.examples.qwen3_int8.export_awq_cpu_package import (
    _channel_smooth_maps,
    _requantize_smoothed_awq,
)


FORMAT = "transformer_npu.qwen25_awq_output_reconstruction.v1"
MINIMUM_A8_SCALE = float(2.0**-24)
# The default remains deliberately small so routine reconstruction is cheap.
# A full W4A8 diagnostic must also be able to fit the Q/K/V and SwiGLU input
# projections: their local errors propagate through RoPE, attention and SiLU
# before either output projection can compensate them.
DEFAULT_PROJECTIONS = ("self_attn.o_proj", "mlp.down_proj")
SUPPORTED_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class OutputReconstructionError(ValueError):
    """The supplied AWQ model, corpus, or regression contract is invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_tensor(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        if not value:
            raise OutputReconstructionError("Linear hook observed an empty result")
        return _first_tensor(value[0])
    return value


def _oracle_calibration_samples(document: dict[str, Any], tokenizer: Any) -> list[list[dict[str, str]]]:
    """Turn a persistent AWQ token oracle into independent chat-prefix samples."""
    turns = document.get("turns")
    if (
        document.get("format") != "transformer_npu.qwen25_multiturn_oracle_tokens.v1"
        or not isinstance(turns, list)
        or not turns
    ):
        raise OutputReconstructionError("Qwen2.5 oracle has an invalid format")
    history: list[dict[str, str]] = [{
        "role": "system",
        "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    }]
    samples: list[list[dict[str, str]]] = []
    for expected_turn, turn in enumerate(turns, start=1):
        if (
            not isinstance(turn, dict)
            or turn.get("turn") != expected_turn
            or not isinstance(turn.get("prompt"), str)
            or not isinstance(turn.get("expected_token_ids"), list)
            or not all(isinstance(token, int) and token >= 0 for token in turn["expected_token_ids"])
        ):
            raise OutputReconstructionError("Qwen2.5 oracle turn is invalid")
        history.append({"role": "user", "content": turn["prompt"]})
        samples.append([dict(message) for message in history])
        answer = tokenizer.decode(turn["expected_token_ids"], skip_special_tokens=True).strip()
        if not answer:
            raise OutputReconstructionError("Qwen2.5 oracle has an empty decoded answer")
        history.append({"role": "assistant", "content": answer})
    return samples


def load_reconstruction_corpora(paths: Sequence[Path], tokenizer: Any) -> tuple[list[list[dict[str, str]]], list[dict[str, str]]]:
    """Load ordinary calibration transcripts and native persistent-session oracles."""
    prompts: list[list[dict[str, str]]] = []
    provenance: list[dict[str, str]] = []
    for path in paths:
        resolved = path.resolve()
        try:
            document = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise OutputReconstructionError(
                f"cannot read reconstruction corpus {resolved}: {error}"
            ) from error
        if isinstance(document, dict) and document.get("format") == \
                "transformer_npu.qwen25_multiturn_oracle_tokens.v1":
            source = _oracle_calibration_samples(document, tokenizer)
            kind = "qwen25_awq_persistent_oracle"
        else:
            source = normalize_calibration_corpus(document)
            kind = "chat_transcript"
        prompts.extend(source)
        provenance.append({
            "path": str(resolved),
            "sha256": _sha256(resolved),
            "kind": kind,
            "samples": str(len(source)),
        })
    if not prompts:
        raise OutputReconstructionError("reconstruction corpus is empty")
    return prompts, provenance


def dynamic_a8_group_partials(
    inputs: np.ndarray,
    codes: np.ndarray,
    zero_points: np.ndarray,
    *,
    group_size: int,
    clipping_ratio: float = 1.0,
) -> np.ndarray:
    """Return deployed per-token-A8 partials with shape ``[rows, groups, N]``.

    ``codes`` and ``zero_points`` are the original affine AWQ values.  The
    output deliberately excludes weight scales so each group scale remains a
    regression variable.  Saturating A8 rounding follows the CPU Matrix
    reference: nearest-even with the signed range [-128, 127].
    """

    source = np.asarray(inputs, dtype=np.float64)
    raw_codes = np.asarray(codes)
    raw_zeros = np.asarray(zero_points)
    if (
        source.ndim != 2
        or raw_codes.ndim != 2
        or raw_zeros.ndim != 2
        or source.shape[1] != raw_codes.shape[0]
        or raw_codes.shape[0] == 0
        or raw_codes.shape[0] % group_size != 0
        or raw_zeros.shape != (raw_codes.shape[0] // group_size, raw_codes.shape[1])
        or not 0.0 < clipping_ratio <= 1.0
        or not np.all(np.isfinite(source))
    ):
        raise OutputReconstructionError("invalid dynamic-A8 partial input")
    maximum = np.max(np.abs(source), axis=1, keepdims=True)
    activation_scale = np.maximum(
        maximum * clipping_ratio / 127.0, MINIMUM_A8_SCALE
    )
    activation = np.clip(np.rint(source / activation_scale), -128.0, 127.0)
    groups = raw_zeros.shape[0]
    result = np.empty(
        (source.shape[0], groups, raw_codes.shape[1]), dtype=np.float64
    )
    for group in range(groups):
        first = group * group_size
        stop = first + group_size
        centered = (
            raw_codes[first:stop].astype(np.float64)
            - raw_zeros[group][np.newaxis, :].astype(np.float64)
        )
        result[:, group, :] = (
            activation[:, first:stop] @ centered
        ) * activation_scale
    return result


def quantized_linear_float(
    inputs: np.ndarray, codes: np.ndarray, zero_points: np.ndarray,
    scales: np.ndarray, *, group_size: int, clipping_ratio: float,
) -> np.ndarray:
    """Emulate the deployed A8×W4 linear value before Matrix output packing."""
    partials = dynamic_a8_group_partials(
        inputs, codes, zero_points, group_size=group_size,
        clipping_ratio=clipping_ratio,
    )
    return np.einsum("rgn,gn->rn", partials, scales, optimize=True).astype(np.float32)


def refit_group_scales(
    partials: np.ndarray,
    targets: np.ndarray,
    original_scales: np.ndarray,
    *,
    ridge: float,
    minimum_ratio: float,
    maximum_ratio: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit one positive scale per AWQ group and output channel.

    The ridge diagonal is normalized to each output channel's observed feature
    energy, keeping one global ``ridge`` meaningful across q/o/down projections.
    """

    features = np.asarray(partials, dtype=np.float64)
    reference = np.asarray(targets, dtype=np.float64)
    baseline = np.asarray(original_scales, dtype=np.float64)
    if (
        features.ndim != 3
        or reference.ndim != 2
        or baseline.ndim != 2
        or features.shape[0] != reference.shape[0]
        or features.shape[1:] != baseline.shape
        or reference.shape[1] != baseline.shape[1]
        or features.shape[0] == 0
        or not math.isfinite(ridge)
        or ridge < 0.0
        or not 0.0 < minimum_ratio <= maximum_ratio
        or not np.all(np.isfinite(features))
        or not np.all(np.isfinite(reference))
        or not np.all(np.isfinite(baseline))
        or np.any(baseline <= 0.0)
    ):
        raise OutputReconstructionError("invalid group-scale reconstruction input")
    # [N, G, G] and [N, G].  Batch solve keeps every output channel independent.
    gram = np.einsum("rgn,rhn->ngh", features, features, optimize=True)
    rhs = np.einsum("rgn,rn->ng", features, reference, optimize=True)
    diagonal = np.diagonal(gram, axis1=1, axis2=2)
    energy = np.maximum(np.mean(diagonal, axis=1), np.finfo(np.float64).tiny)
    regularization = ridge * energy
    groups = baseline.shape[0]
    system = gram + regularization[:, np.newaxis, np.newaxis] * np.eye(groups)
    rhs += regularization[:, np.newaxis] * baseline.T
    try:
        fitted = np.linalg.solve(system, rhs[..., np.newaxis])[..., 0].T
    except np.linalg.LinAlgError as error:
        raise OutputReconstructionError("group-scale ridge solve failed") from error
    ratios = fitted / baseline
    clipped_ratios = np.clip(ratios, minimum_ratio, maximum_ratio)
    result = (baseline * clipped_ratios).astype(np.float32)
    baseline_output = np.einsum("rgn,gn->rn", features, baseline, optimize=True)
    fitted_output = np.einsum(
        "rgn,gn->rn", features, result.astype(np.float64), optimize=True
    )
    denominator = max(float(np.linalg.norm(reference)), np.finfo(np.float64).tiny)
    return result, {
        "baseline_relative_l2": float(np.linalg.norm(baseline_output - reference) / denominator),
        "fitted_relative_l2": float(np.linalg.norm(fitted_output - reference) / denominator),
        "ratio_min_unclipped": float(np.min(ratios)),
        "ratio_max_unclipped": float(np.max(ratios)),
        "ratio_min": float(np.min(clipped_ratios)),
        "ratio_max": float(np.max(clipped_ratios)),
        "clipped_fraction": float(np.mean(ratios != clipped_ratios)),
    }


def select_clipping_reconstruction(
    train_inputs: np.ndarray,
    train_outputs: np.ndarray,
    validation_inputs: np.ndarray,
    validation_outputs: np.ndarray,
    codes: np.ndarray,
    zero_points: np.ndarray,
    original_scales: np.ndarray,
    *,
    group_size: int,
    clipping_candidates: Sequence[float],
    ridge: float,
    minimum_ratio: float,
    maximum_ratio: float,
    maximum_baseline_relative_l2: float,
    require_improvement: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit and select a projection-local A8 clipping threshold.

    Each threshold receives an independent scale fit using only training rows.
    Selection then uses only held-out rows.  This is deliberately performed per
    Linear projection, rather than per Transformer layer: Q/K/V, O and each
    MLP input have materially different activation distributions even within
    one block.
    """

    if not clipping_candidates or any(
            not math.isfinite(candidate) or not 0.0 < candidate <= 1.0
            for candidate in clipping_candidates):
        raise OutputReconstructionError("invalid clipping reconstruction candidates")
    if not math.isfinite(maximum_baseline_relative_l2) or \
            maximum_baseline_relative_l2 <= 0.0:
        raise OutputReconstructionError("invalid clipping reconstruction baseline limit")

    denominator = max(
        float(np.linalg.norm(validation_outputs)), np.finfo(np.float64).tiny
    )
    candidates: list[dict[str, Any]] = []
    for clipping_ratio in clipping_candidates:
        train_partials = dynamic_a8_group_partials(
            train_inputs, codes, zero_points, group_size=group_size,
            clipping_ratio=clipping_ratio,
        )
        fitted, train_metrics = refit_group_scales(
            train_partials, train_outputs, original_scales, ridge=ridge,
            minimum_ratio=minimum_ratio, maximum_ratio=maximum_ratio,
        )
        validation_partials = dynamic_a8_group_partials(
            validation_inputs, codes, zero_points, group_size=group_size,
            clipping_ratio=clipping_ratio,
        )
        baseline = np.einsum(
            "rgn,gn->rn", validation_partials, original_scales, optimize=True
        )
        reconstructed = np.einsum(
            "rgn,gn->rn", validation_partials, fitted, optimize=True
        )
        validation_metrics = {
            "baseline_relative_l2": float(
                np.linalg.norm(baseline - validation_outputs) / denominator
            ),
            "fitted_relative_l2": float(
                np.linalg.norm(reconstructed - validation_outputs) / denominator
            ),
        }
        baseline_compatible = (
            validation_metrics["baseline_relative_l2"]
            <= maximum_baseline_relative_l2
        )
        accepted = baseline_compatible and (
            not require_improvement
            or validation_metrics["fitted_relative_l2"]
            < validation_metrics["baseline_relative_l2"]
        )
        candidates.append({
            "activation_clipping_ratio": float(clipping_ratio),
            "fitted": fitted,
            "train": train_metrics,
            "validation": validation_metrics,
            "baseline_compatible": baseline_compatible,
            "accepted": accepted,
        })

    compatible = [item for item in candidates if item["baseline_compatible"]]
    # Keep a deterministic diagnostic record even if this projection cannot be
    # exported.  An incompatible candidate must never win merely because its
    # scale fit hides a different mathematical operator.
    selection_pool = compatible or candidates
    selected = min(
        selection_pool,
        key=lambda item: (
            item["validation"]["fitted_relative_l2"],
            item["activation_clipping_ratio"],
        ),
    )
    report_candidates = [{
        key: value for key, value in item.items() if key != "fitted"
    } for item in candidates]
    return selected["fitted"], {
        key: value for key, value in selected.items() if key != "fitted"
    } | {"clipping_candidates": report_candidates}


@dataclass
class _LinearSamples:
    name: str
    codes: np.ndarray
    zero_points: np.ndarray
    scales: np.ndarray
    group_size: int
    train_inputs: list[np.ndarray] = field(default_factory=list)
    train_outputs: list[np.ndarray] = field(default_factory=list)
    validation_inputs: list[np.ndarray] = field(default_factory=list)
    validation_outputs: list[np.ndarray] = field(default_factory=list)

    def append(self, inputs: Any, outputs: Any, *, validation: bool, rows: int) -> None:
        source = inputs.detach().to(dtype=inputs.dtype, device="cpu").float().numpy()
        target = outputs.detach().to(dtype=outputs.dtype, device="cpu").float().numpy()
        source = source.reshape(-1, source.shape[-1])
        target = target.reshape(-1, target.shape[-1])
        if source.shape[0] != target.shape[0] or source.shape[1] != self.codes.shape[0]:
            raise OutputReconstructionError(f"{self.name} hook shape changed")
        count = min(rows, source.shape[0])
        indices = np.linspace(0, source.shape[0] - 1, num=count, dtype=np.int64)
        selected_inputs = np.ascontiguousarray(source[indices])
        selected_outputs = np.ascontiguousarray(target[indices])
        if validation:
            self.validation_inputs.append(selected_inputs)
            self.validation_outputs.append(selected_outputs)
        else:
            self.train_inputs.append(selected_inputs)
            self.train_outputs.append(selected_outputs)


def _load_awq_weights(handle: Any, prefix: str, group_size: int) -> Any:
    return unpack_awq_gemm(
        handle.get_tensor(prefix + ".qweight").cpu().numpy(),
        handle.get_tensor(prefix + ".qzeros").cpu().numpy(),
        handle.get_tensor(prefix + ".scales").cpu().numpy(),
        group_size=group_size,
    )


def _copy_smoothed_awq_teacher(
    model: Any,
    handle: Any,
    *,
    norm_factors: dict[str, np.ndarray],
    weight_factors: dict[str, np.ndarray],
    group_size: int,
    torch: Any,
) -> None:
    """Apply the exporter's SmoothQuant/requantization transform to teacher."""
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, factors in norm_factors.items():
            parameter = parameters.get(name)
            if parameter is None or tuple(parameter.shape) != tuple(factors.shape):
                raise OutputReconstructionError(
                    f"channel SmoothQuant norm is absent or has wrong shape: {name}"
                )
            parameter.copy_(
                parameter / torch.from_numpy(factors).to(
                    dtype=parameter.dtype, device=parameter.device
                )
            )
        for name, factors in weight_factors.items():
            parameter = parameters.get(name)
            if parameter is None:
                raise OutputReconstructionError(
                    f"channel SmoothQuant weight is absent: {name}"
                )
            awq = _load_awq_weights(handle, name.removesuffix(".weight"), group_size)
            smoothed = _requantize_smoothed_awq(awq, factors)
            groups = np.arange(smoothed.k, dtype=np.int64) // group_size
            dense = (
                smoothed.codes.astype(np.float32)
                - smoothed.zero_points[groups].astype(np.float32)
            ) * smoothed.scales[groups].astype(np.float32)
            if tuple(parameter.shape) != tuple(dense.T.shape):
                raise OutputReconstructionError(
                    f"channel SmoothQuant weight shape changed: {name}"
                )
            parameter.copy_(torch.from_numpy(dense.T).to(
                dtype=parameter.dtype, device=parameter.device
            ))


def build_profile(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    try:
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer
    except ImportError as error:
        raise OutputReconstructionError(
            "PyTorch, Transformers, and safetensors are required"
        ) from error
    from compiler.examples.qwen3_int8.chat_python_worker import load_awq_model

    checkpoint = args.checkpoint.resolve()
    corpus_paths = [args.corpus.resolve(), *(path.resolve() for path in args.additional_corpus)]
    tokenizer_path = args.tokenizer.resolve()
    config_path = checkpoint / "config.json"
    model_path = checkpoint / "model.safetensors"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        raise OutputReconstructionError("AWQ checkpoint has no quantization_config")
    group_size = int(quantization.get("group_size", 0))
    layers = int(config.get("num_hidden_layers", 0))
    if group_size <= 0 or layers <= 0:
        raise OutputReconstructionError("AWQ checkpoint geometry is invalid")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    prompts, corpus_provenance = load_reconstruction_corpora(corpus_paths, tokenizer)
    if len(prompts) <= args.validation_samples:
        raise OutputReconstructionError("corpus must contain training and validation samples")
    token_rows = [
        chat_template_token_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        )
        for messages in prompts
    ]
    projection_set = frozenset(args.projection or DEFAULT_PROJECTIONS)
    model = load_awq_model(checkpoint, torch, torch.device("cpu"), dtype=torch.float32)
    selected_modules = {
        name: module
        for name, module in model.named_modules()
        if any(name.endswith(projection) for projection in projection_set)
    }
    expected = layers * len(projection_set)
    if len(selected_modules) != expected:
        raise OutputReconstructionError(
            f"selected {len(selected_modules)} Linears, expected {expected}"
        )
    norm_factors, weight_factors, _ = _channel_smooth_maps(
        args.channel_smooth_profile,
        layers=layers,
        hidden_size=int(config.get("hidden_size", 0)),
        group_size=group_size,
    )
    samples: dict[str, _LinearSamples] = {}
    with safe_open(model_path, framework="pt", device="cpu") as handle:
        if norm_factors or weight_factors:
            _copy_smoothed_awq_teacher(
                model, handle, norm_factors=norm_factors,
                weight_factors=weight_factors, group_size=group_size, torch=torch,
            )
        for name in selected_modules:
            awq = _load_awq_weights(handle, name, group_size)
            factors = weight_factors.get(name + ".weight")
            if factors is not None:
                awq = _requantize_smoothed_awq(awq, factors)
            samples[name] = _LinearSamples(
                name=name,
                codes=np.ascontiguousarray(awq.codes),
                zero_points=np.ascontiguousarray(awq.zero_points),
                scales=np.ascontiguousarray(awq.scales),
                group_size=group_size,
            )
    active_validation = False
    handles = []
    for name, module in selected_modules.items():
        item = samples[name]

        def hook(_module: Any, inputs: Any, output: Any, *, item: _LinearSamples = item) -> None:
            item.append(inputs[0], _first_tensor(output), validation=active_validation,
                        rows=args.rows_per_sample)

        handles.append(module.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            split = len(token_rows) - args.validation_samples
            for index, token_ids in enumerate(token_rows):
                active_validation = index >= split
                model(
                    input_ids=torch.tensor([token_ids], dtype=torch.long),
                    use_cache=False,
                    return_dict=True,
                )
    finally:
        for handle in handles:
            handle.remove()
    arrays: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    fitted_by_name: dict[str, tuple[np.ndarray, float]] = {}
    def reconstruction_order(item: str) -> tuple[str, int]:
        if item.endswith(".mlp.down_proj"):
            return item.removesuffix(".mlp.down_proj"), 2
        if item.endswith(".mlp.gate_proj") or item.endswith(".mlp.up_proj"):
            return item.rsplit(".mlp.", 1)[0], 1
        return item, 0
    for index, name in enumerate(sorted(samples, key=reconstruction_order)):
        item = samples[name]
        if not item.train_inputs or not item.validation_inputs:
            raise OutputReconstructionError(f"{name} has no train/validation samples")
        train_inputs = np.concatenate(item.train_inputs, axis=0)
        train_outputs = np.concatenate(item.train_outputs, axis=0)
        validation_inputs = np.concatenate(item.validation_inputs, axis=0)
        validation_outputs = np.concatenate(item.validation_outputs, axis=0)
        if args.block_aware_mlp_down and name.endswith(".mlp.down_proj"):
            root = name.removesuffix(".mlp.down_proj")
            gate = fitted_by_name.get(root + ".mlp.gate_proj")
            up = fitted_by_name.get(root + ".mlp.up_proj")
            if gate is not None and up is not None:
                gate_item, up_item = samples[root + ".mlp.gate_proj"], samples[root + ".mlp.up_proj"]
                def swiglu_input(source: np.ndarray) -> np.ndarray:
                    g = quantized_linear_float(source, gate_item.codes, gate_item.zero_points, gate[0], group_size=gate_item.group_size, clipping_ratio=gate[1])
                    u = quantized_linear_float(source, up_item.codes, up_item.zero_points, up[0], group_size=up_item.group_size, clipping_ratio=up[1])
                    return (g / (1.0 + np.exp(-g)) * u).astype(np.float32)
                train_inputs = swiglu_input(np.concatenate(gate_item.train_inputs, axis=0))
                validation_inputs = swiglu_input(np.concatenate(gate_item.validation_inputs, axis=0))
        fitted, selection = select_clipping_reconstruction(
            train_inputs, train_outputs, validation_inputs, validation_outputs,
            item.codes, item.zero_points, item.scales, group_size=item.group_size,
            clipping_candidates=args.clipping_candidates, ridge=args.ridge,
            minimum_ratio=args.minimum_ratio, maximum_ratio=args.maximum_ratio,
            maximum_baseline_relative_l2=args.maximum_baseline_relative_l2,
            require_improvement=args.accept_validation_improvement,
        )
        record = {
            "name": name + ".weight",
            "shape": [int(value) for value in fitted.shape],
            "activation_clipping_ratio": selection["activation_clipping_ratio"],
            "train_rows": int(train_inputs.shape[0]),
            "validation_rows": int(validation_inputs.shape[0]),
            "train": selection["train"],
            "validation": selection["validation"],
            "baseline_compatible": selection["baseline_compatible"],
            "accepted": selection["accepted"],
            "clipping_candidates": selection["clipping_candidates"],
        }
        evaluations.append(record)
        fitted_by_name[name] = (fitted, selection["activation_clipping_ratio"])
        if record["accepted"]:
            key = f"scale_{index}"
            arrays[key] = fitted.astype("<f4", copy=False)
            records.append({**record, "array": key})
    if not records:
        raise OutputReconstructionError(
            "no reconstructed group scale improved the validation criterion"
        )
    metadata = {
        "format": FORMAT,
        "algorithm": {
            "name": "fixed_awq_code_zero_output_aware_group_scale_ridge",
            "activation_quantization": "symmetric_dynamic_per_token_int8",
            "clipping_candidates": list(args.clipping_candidates),
            "ridge": args.ridge,
            "scale_ratio_range": [args.minimum_ratio, args.maximum_ratio],
            "runtime_contract": "wide_integer_group_accumulation_one_final_rne",
        },
        "model": {
            "checkpoint": str(checkpoint),
            "model_sha256": _sha256(model_path),
            "config_sha256": _sha256(config_path),
            "layers": layers,
            "group_size": group_size,
        },
        "corpus": {
            "sources": corpus_provenance,
            "samples": len(prompts),
            "validation_samples": args.validation_samples,
            "rows_per_sample": args.rows_per_sample,
        },
        "channel_smooth": (
            None if args.channel_smooth_profile is None else {
                "path": str(args.channel_smooth_profile.resolve()),
                "sha256": _sha256(args.channel_smooth_profile.resolve()),
            }
        ),
        "weights": records,
        "evaluations": evaluations,
    }
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    return metadata, arrays


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument(
        "--additional-corpus", type=Path, action="append", default=[],
        help="additional transcript or Qwen2.5 persistent-session oracle",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--projection", action="append", choices=SUPPORTED_PROJECTIONS,
        help="repeat to fit an explicit projection set; defaults to O and down",
    )
    parser.add_argument("--rows-per-sample", type=int, default=8)
    parser.add_argument("--validation-samples", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    parser.add_argument("--minimum-ratio", type=float, default=0.5)
    parser.add_argument("--maximum-ratio", type=float, default=1.5)
    parser.add_argument(
        "--maximum-baseline-relative-l2", type=float, default=0.25,
        help="reject a projection whose unmodified A8 feature model does not match its teacher",
    )
    parser.add_argument("--clipping-ratio", type=float, default=1.0)
    parser.add_argument(
        "--block-aware-mlp-down", action="store_true",
        help="fit down_proj against quantized gate/up SwiGLU inputs",
    )
    parser.add_argument(
        "--clipping-candidate", type=float, action="append", default=[],
        help=("candidate per-token A8 clipping alpha; repeat to search per "
              "projection on held-out rows. Defaults to --clipping-ratio."),
    )
    parser.add_argument(
        "--channel-smooth-profile", type=Path,
        help="optional SmoothQuant profile whose exact transformed teacher is fitted",
    )
    parser.add_argument(
        "--accept-validation-improvement",
        action="store_true",
        help="emit only weights whose held-out relative-L2 strictly improves",
    )
    args = parser.parse_args(argv)
    if args.rows_per_sample <= 0 or args.validation_samples <= 0:
        parser.error("sample counts must be positive")
    if args.ridge < 0.0 or not math.isfinite(args.ridge):
        parser.error("--ridge must be finite and non-negative")
    if not 0.0 < args.minimum_ratio <= args.maximum_ratio:
        parser.error("scale ratio range is invalid")
    if (not math.isfinite(args.maximum_baseline_relative_l2)
            or args.maximum_baseline_relative_l2 <= 0.0):
        parser.error("--maximum-baseline-relative-l2 must be positive and finite")
    if not 0.0 < args.clipping_ratio <= 1.0:
        parser.error("--clipping-ratio must be in (0, 1]")
    if any(not 0.0 < candidate <= 1.0 or not math.isfinite(candidate)
           for candidate in args.clipping_candidate):
        parser.error("--clipping-candidate values must be finite and in (0, 1]")
    # A tuple is immutable after parsing and makes the profile builder's
    # selection contract explicit. Keep the legacy one-value option fully
    # compatible with existing exporter commands.
    args.clipping_candidates = tuple(
        args.clipping_candidate or [args.clipping_ratio]
    )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        metadata, arrays = build_profile(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        temporary.replace(args.output)
        args.report.write_text(
            json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            "QWEN25_OUTPUT_RECONSTRUCTION_PASS "
            f"weights={len(metadata['weights'])} output={args.output}"
        )
        return 0
    except (OutputReconstructionError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"qwen25_w4a8_output_reconstruction.py: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
