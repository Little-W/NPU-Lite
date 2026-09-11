#!/usr/bin/env python3
"""Calibrate static W4A8 activations from the official Qwen2.5 AWQ model.

The default calibration input is a single ChatML user turn containing ``你好``.
An explicit JSON message transcript or a corpus of independent transcripts may
be supplied to cover different prompt lengths, subjects, languages, assistant
history, and later-user activation distributions without changing the
static-scale runtime contract.  Calibration uses affine INT4 AWQ weights from
``Qwen/Qwen2.5-0.5B-Instruct-AWQ``, deterministic CPU float32 evaluation of
those dequantized AWQ codes, and one greedy next-token decision after the last
message.  Tokenizer files are resolved separately
and never cause a dense model weight to be downloaded.  Forward hooks observe
every prompt position at every transformer Linear boundary and the graph
boundaries needed by the static NPU exporter.  The full-position range is
required because one static NPU scale is shared by prompt prefill and decode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))


FORMAT = "transformer_npu.qwen25_w4a8_calibration.v2"
FORMAT_VERSION = 2
TOOL_VERSION = "1.5.0"
CALIBRATION_CORPUS_FORMAT = "transformer_npu.qwen25_calibration_corpus.v1"
ATTENTION_FORMAT = "transformer_npu.qwen25_attention_static_calibration.v1"
ATTENTION_FORMAT_VERSION = 1
ATTENTION_TENSOR_ROLES = (
    "query_post_rope",
    "key_post_rope",
    "qk_score",
    "softmax_probability",
    "pv_context",
)
REQUIRED_CONDA_ENV = "tf_2_18"
MODEL_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
TOKENIZER_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = "你好"
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
DEFAULT_HEADROOM = 1.05
TARGET_MIN = -127
TARGET_MAX = 127
_MINIMUM_SCALE = 2.0**-24
_QUANTIZED_LINEAR_LEAVES = frozenset(
    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
)
_EXPECTED_GEOMETRY = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
}


class Qwen25CalibrationError(ValueError):
    """The requested run cannot produce the fixed calibration contract."""


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def symmetric_int8_scale(maximum: float, headroom: float = DEFAULT_HEADROOM) -> float:
    """Return a positive, finite binary32 scale for signed symmetric INT8."""

    if not math.isfinite(maximum) or maximum < 0.0:
        raise Qwen25CalibrationError(
            "activation maximum must be finite and non-negative"
        )
    if not math.isfinite(headroom) or headroom < 1.0:
        raise Qwen25CalibrationError("calibration headroom must be finite and >= 1")
    result = _f32(max(maximum * headroom / TARGET_MAX, _MINIMUM_SCALE))
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen25CalibrationError(
            "activation scale is not representable as positive binary32"
        )
    return result


def _first_tensor(value: Any) -> Any:
    """Select the tensor-valued data output from common Transformers returns."""

    if isinstance(value, (tuple, list)):
        if not value:
            raise Qwen25CalibrationError("hook observed an empty tensor tuple")
        return _first_tensor(value[0])
    if isinstance(value, Mapping):
        for key in ("last_hidden_state", "logits"):
            if key in value:
                return _first_tensor(value[key])
    return value


@dataclass
class _ObservedRange:
    role: str
    shape: tuple[int, ...]
    source_dtype: str
    minimum: float
    maximum: float
    channel_minimum: tuple[float, ...] | None = None
    channel_maximum: tuple[float, ...] | None = None
    observations: int = 1

    @property
    def absolute_maximum(self) -> float:
        return max(abs(self.minimum), abs(self.maximum))

    def update(
        self,
        *,
        role: str,
        shape: tuple[int, ...],
        source_dtype: str,
        minimum: float,
        maximum: float,
        channel_minimum: tuple[float, ...] | None,
        channel_maximum: tuple[float, ...] | None,
        name: str,
    ) -> None:
        shape_compatible = (
            len(shape) == len(self.shape)
            and bool(shape)
            and shape[-1] == self.shape[-1]
        )
        if role != self.role or not shape_compatible or source_dtype != self.source_dtype:
            raise Qwen25CalibrationError(
                f"tensor {name!r} changed role, shape, or dtype during calibration"
            )
        # Independent prompts have different sequence lengths.  Preserve the
        # largest observed extent while requiring the feature/channel axis to
        # remain invariant.
        self.shape = tuple(max(old, new) for old, new in zip(self.shape, shape, strict=True))
        self.minimum = min(self.minimum, minimum)
        self.maximum = max(self.maximum, maximum)
        if (channel_minimum is None) != (channel_maximum is None):
            raise Qwen25CalibrationError(
                f"tensor {name!r} has incomplete per-channel statistics"
            )
        if channel_minimum is not None:
            if self.channel_minimum is None or self.channel_maximum is None:
                raise Qwen25CalibrationError(
                    f"tensor {name!r} changed per-channel statistics coverage"
                )
            if (
                len(channel_minimum) != len(self.channel_minimum)
                or len(channel_maximum) != len(self.channel_maximum)
            ):
                raise Qwen25CalibrationError(
                    f"tensor {name!r} changed channel count during calibration"
                )
            self.channel_minimum = tuple(
                min(old, new)
                for old, new in zip(
                    self.channel_minimum, channel_minimum, strict=True
                )
            )
            self.channel_maximum = tuple(
                max(old, new)
                for old, new in zip(
                    self.channel_maximum, channel_maximum, strict=True
                )
            )
        elif self.channel_minimum is not None or self.channel_maximum is not None:
            raise Qwen25CalibrationError(
                f"tensor {name!r} changed per-channel statistics coverage"
            )
        self.observations += 1


class ActivationRangeRecorder:
    """Collect finite per-tensor ranges without retaining model activations."""

    def __init__(self, *, decode_position_only: bool = False) -> None:
        self._ranges: dict[str, _ObservedRange] = {}
        self.decode_position_only = decode_position_only

    def observe(self, name: str, role: str, value: Any) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("PyTorch is required for calibration") from error
        tensor = _first_tensor(value)
        if not isinstance(tensor, torch.Tensor):
            raise Qwen25CalibrationError(f"hook {name!r} did not observe a tensor")
        if tensor.numel() == 0:
            raise Qwen25CalibrationError(f"hook {name!r} observed an empty tensor")
        detached = tensor.detach().to(dtype=torch.float32)
        if self.decode_position_only and detached.ndim >= 3:
            detached = detached[..., -1:, :]
        minimum, maximum = torch.aminmax(detached)
        minimum_value = float(minimum.cpu())
        maximum_value = float(maximum.cpu())
        if not math.isfinite(minimum_value) or not math.isfinite(maximum_value):
            raise Qwen25CalibrationError(f"hook {name!r} observed NaN or infinity")
        shape = tuple(int(dimension) for dimension in tensor.shape)
        source_dtype = str(tensor.dtype).removeprefix("torch.")
        channel_minimum: tuple[float, ...] | None = None
        channel_maximum: tuple[float, ...] | None = None
        if role in ("quantized_linear_input", "quantized_linear_output"):
            reduction_dimensions = tuple(range(max(0, detached.ndim - 1)))
            if reduction_dimensions:
                channel_low = torch.amin(detached, dim=reduction_dimensions)
                channel_high = torch.amax(detached, dim=reduction_dimensions)
            else:
                channel_low = detached
                channel_high = detached
            channel_minimum = tuple(
                float(value) for value in channel_low.reshape(-1).cpu().tolist()
            )
            channel_maximum = tuple(
                float(value) for value in channel_high.reshape(-1).cpu().tolist()
            )
        current = self._ranges.get(name)
        if current is None:
            self._ranges[name] = _ObservedRange(
                role=role,
                shape=shape,
                source_dtype=source_dtype,
                minimum=minimum_value,
                maximum=maximum_value,
                channel_minimum=channel_minimum,
                channel_maximum=channel_maximum,
            )
        else:
            current.update(
                role=role,
                shape=shape,
                source_dtype=source_dtype,
                minimum=minimum_value,
                maximum=maximum_value,
                channel_minimum=channel_minimum,
                channel_maximum=channel_maximum,
                name=name,
            )

    def tensor_profiles(self, headroom: float = DEFAULT_HEADROOM) -> list[dict[str, Any]]:
        profiles: list[dict[str, Any]] = []
        for name, observed in sorted(self._ranges.items()):
            layer = _layer_index(name)
            profile: dict[str, Any] = {
                "absolute_maximum": _f32(observed.absolute_maximum),
                "layer": layer,
                "maximum": _f32(observed.maximum),
                "minimum": _f32(observed.minimum),
                "name": name,
                "observation_count": observed.observations,
                "quantization": {
                    "dtype": "int8",
                    "scale": symmetric_int8_scale(
                        observed.absolute_maximum, headroom
                    ),
                    "zero_point": 0,
                },
                "role": observed.role,
                "shape": list(observed.shape),
                "source_dtype": observed.source_dtype,
            }
            if (
                observed.channel_minimum is not None
                and observed.channel_maximum is not None
            ):
                channel_absolute_maximum = tuple(
                    max(abs(low), abs(high))
                    for low, high in zip(
                        observed.channel_minimum,
                        observed.channel_maximum,
                        strict=True,
                    )
                )
                profile["channel_statistics"] = {
                    "axis": -1,
                    "count": len(channel_absolute_maximum),
                    "minimum": [_f32(value) for value in observed.channel_minimum],
                    "maximum": [_f32(value) for value in observed.channel_maximum],
                    "absolute_maximum": [
                        _f32(value) for value in channel_absolute_maximum
                    ],
                    "symmetric_int8_scale_candidate": [
                        symmetric_int8_scale(value, headroom)
                        for value in channel_absolute_maximum
                    ],
                    "runtime_selected": False,
                }
            profiles.append(profile)
        return profiles

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._ranges)


def _symmetric_scale(maximum: float, quantized_maximum: int, headroom: float) -> float:
    if quantized_maximum <= 0:
        raise Qwen25CalibrationError("quantized maximum must be positive")
    if not math.isfinite(maximum) or maximum < 0.0:
        raise Qwen25CalibrationError("tensor maximum must be finite and non-negative")
    if not math.isfinite(headroom) or headroom < 1.0:
        raise Qwen25CalibrationError("calibration headroom must be finite and >= 1")
    result = _f32(max(maximum * headroom / quantized_maximum, _MINIMUM_SCALE))
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen25CalibrationError("tensor scale is not a positive binary32 value")
    return result


def _attention_tensor_profile(
    tensor: Any,
    *,
    dtype: str,
    quantized_maximum: int,
    headroom: float,
    observed_element_count: int | None = None,
    semantic_scale: float | None = None,
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - CLI dependency error.
        raise Qwen25CalibrationError("PyTorch is required for calibration") from error
    values = tensor.detach().to(dtype=torch.float32)
    if values.numel() == 0:
        raise Qwen25CalibrationError("attention calibration observed an empty tensor")
    minimum, maximum = torch.aminmax(values)
    minimum_value = float(minimum.cpu())
    maximum_value = float(maximum.cpu())
    if not math.isfinite(minimum_value) or not math.isfinite(maximum_value):
        raise Qwen25CalibrationError("attention calibration observed NaN or infinity")
    absolute_maximum = max(abs(minimum_value), abs(maximum_value))
    if semantic_scale is None:
        scale = _symmetric_scale(absolute_maximum, quantized_maximum, headroom)
        scale_source = "observed_absolute_maximum_with_headroom"
    else:
        scale = _f32(semantic_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise Qwen25CalibrationError("semantic attention scale must be positive")
        scale_source = "semantic_range"
    return {
        "absolute_maximum": _f32(absolute_maximum),
        "maximum": _f32(maximum_value),
        "minimum": _f32(minimum_value),
        "observed_element_count": int(
            values.numel()
            if observed_element_count is None
            else observed_element_count
        ),
        "quantization": {
            "dtype": dtype,
            "scale": scale,
            "scale_source": scale_source,
            "zero_point": 0,
        },
        "shape": [int(dimension) for dimension in values.shape],
        "source_dtype": str(tensor.dtype).removeprefix("torch."),
    }


class AttentionRangeRecorder:
    """Capture projection results and derive the complete causal attention graph.

    These ranges are calculated once by the model compiler.  Every emitted
    scale is a constant for later prefill/decode launches; the runtime must not
    perform a maximum reduction or choose a dynamic scale.
    """

    def __init__(self) -> None:
        self._layers: dict[int, dict[str, Any]] = {}
        self._position_embeddings: tuple[Any, Any] | None = None

    def observe_position_embeddings(self, value: Any) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("PyTorch is required for calibration") from error
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 2
            or not all(isinstance(item, torch.Tensor) for item in value)
        ):
            raise Qwen25CalibrationError("RoPE module did not return cosine/sine tensors")
        cosine, sine = value
        if cosine.shape != sine.shape or cosine.ndim != 3 or cosine.shape[0] != 1:
            raise Qwen25CalibrationError("RoPE cosine/sine shape is invalid")
        if not bool(torch.isfinite(cosine).all()) or not bool(torch.isfinite(sine).all()):
            raise Qwen25CalibrationError("RoPE cosine/sine contains NaN or infinity")
        if self._position_embeddings is not None:
            raise Qwen25CalibrationError("RoPE position embeddings were observed more than once")
        self._position_embeddings = (
            cosine.detach().to(dtype=torch.float32, device="cpu").clone(),
            sine.detach().to(dtype=torch.float32, device="cpu").clone(),
        )

    def observe(self, layer: int, role: str, value: Any) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("PyTorch is required for calibration") from error
        tensor = _first_tensor(value)
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
            raise Qwen25CalibrationError(
                f"attention layer {layer} role {role!r} did not observe a tensor"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise Qwen25CalibrationError(
                f"attention layer {layer} role {role!r} observed NaN or infinity"
            )
        layer_values = self._layers.setdefault(layer, {})
        if role in layer_values:
            raise Qwen25CalibrationError(
                f"attention layer {layer} role {role!r} was observed more than once"
            )
        layer_values[role] = tensor.detach().to(dtype=torch.float32, device="cpu").clone()

    def layer_profiles(self, config: Any, headroom: float) -> list[dict[str, Any]]:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("PyTorch is required for calibration") from error
        query_heads = int(config.num_attention_heads)
        key_value_heads = int(config.num_key_value_heads)
        hidden_size = int(config.hidden_size)
        layer_count = int(config.num_hidden_layers)
        if query_heads <= 0 or key_value_heads <= 0 or query_heads % key_value_heads:
            raise Qwen25CalibrationError("attention head geometry is invalid")
        if hidden_size % query_heads:
            raise Qwen25CalibrationError("hidden size does not divide attention heads")
        head_dimension = hidden_size // query_heads
        rope_scaling = getattr(config, "rope_scaling", None)
        default_rope = isinstance(rope_scaling, Mapping) and (
            rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            == "default"
        ) and set(rope_scaling).issubset({"rope_type", "type", "rope_theta"})
        if rope_scaling not in (None, {}) and not default_rope:
            raise Qwen25CalibrationError(
                "Qwen2.5 attention calibration does not support scaled RoPE"
            )
        if set(self._layers) != set(range(layer_count)):
            raise Qwen25CalibrationError(
                f"attention calibration expected layers 0..{layer_count - 1}, "
                f"observed {sorted(self._layers)}"
            )
        if self._position_embeddings is None:
            raise Qwen25CalibrationError("attention calibration did not observe RoPE")
        cosine, sine = self._position_embeddings

        try:
            from transformers.models.qwen2.modeling_qwen2 import (
                apply_rotary_pos_emb,
                repeat_kv,
            )
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("Transformers Qwen2 attention is required") from error

        profiles: list[dict[str, Any]] = []
        for layer in range(layer_count):
            captured = self._layers[layer]
            required = {"query_projection", "key_projection", "value_projection", "context"}
            if set(captured) != required:
                raise Qwen25CalibrationError(
                    f"attention layer {layer} roles mismatch: "
                    f"expected {sorted(required)}, observed {sorted(captured)}"
                )
            query = captured["query_projection"]
            key = captured["key_projection"]
            value = captured["value_projection"]
            context = captured["context"]
            if query.ndim != 3 or query.shape[0] != 1:
                raise Qwen25CalibrationError("attention calibration requires batch size one")
            sequence_length = int(query.shape[1])
            expected_shapes = {
                "query_projection": (1, sequence_length, query_heads * head_dimension),
                "key_projection": (1, sequence_length, key_value_heads * head_dimension),
                "value_projection": (1, sequence_length, key_value_heads * head_dimension),
                "context": (1, sequence_length, hidden_size),
            }
            for role, expected_shape in expected_shapes.items():
                if tuple(captured[role].shape) != expected_shape:
                    raise Qwen25CalibrationError(
                        f"attention layer {layer} role {role!r} shape must be "
                        f"{expected_shape}, observed {tuple(captured[role].shape)}"
                    )
            if tuple(cosine.shape) != (1, sequence_length, head_dimension):
                raise Qwen25CalibrationError(
                    "RoPE cosine/sine shape does not match the attention projection"
                )

            query = query.view(1, sequence_length, query_heads, head_dimension).transpose(1, 2)
            key = key.view(1, sequence_length, key_value_heads, head_dimension).transpose(1, 2)
            value = value.view(1, sequence_length, key_value_heads, head_dimension).transpose(1, 2)
            query_rope, key_rope = apply_rotary_pos_emb(
                query, key, cosine, sine
            )
            repeat = query_heads // key_value_heads
            key_repeated = repeat_kv(key_rope, repeat)
            value_repeated = repeat_kv(value, repeat)
            scores = torch.matmul(query_rope, key_repeated.transpose(2, 3)) / math.sqrt(
                head_dimension
            )
            causal_mask = torch.tril(
                torch.ones((sequence_length, sequence_length), dtype=torch.bool)
            ).view(1, 1, sequence_length, sequence_length)
            valid_scores = scores.masked_select(causal_mask)
            masked_scores = scores.masked_fill(~causal_mask, float("-inf"))
            probabilities = torch.softmax(masked_scores, dim=-1)
            valid_probabilities = probabilities.masked_select(causal_mask)
            derived_context = torch.matmul(probabilities, value_repeated)
            derived_context = (
                derived_context.transpose(1, 2)
                .contiguous()
                .view(1, sequence_length, hidden_size)
            )
            context_error = float(torch.max(torch.abs(derived_context - context)))
            if not math.isfinite(context_error) or context_error > 2.0e-4:
                raise Qwen25CalibrationError(
                    f"attention layer {layer} derived context differs from model output "
                    f"by {context_error:.9g}"
                )

            valid_element_count = (
                query_heads * sequence_length * (sequence_length + 1) // 2
            )
            tensors = {
                "query_post_rope": _attention_tensor_profile(
                    query_rope,
                    dtype="int16",
                    quantized_maximum=32767,
                    headroom=headroom,
                ),
                "key_post_rope": _attention_tensor_profile(
                    key_rope,
                    dtype="int16",
                    quantized_maximum=32767,
                    headroom=headroom,
                ),
                "qk_score": _attention_tensor_profile(
                    valid_scores,
                    dtype="int16",
                    quantized_maximum=32767,
                    headroom=headroom,
                    observed_element_count=valid_element_count,
                ),
                "softmax_probability": _attention_tensor_profile(
                    valid_probabilities,
                    dtype="int16",
                    quantized_maximum=32767,
                    headroom=1.0,
                    observed_element_count=valid_element_count,
                    semantic_scale=1.0 / 32767.0,
                ),
                "pv_context": _attention_tensor_profile(
                    derived_context,
                    dtype="int8",
                    quantized_maximum=127,
                    headroom=headroom,
                ),
            }
            profiles.append(
                {
                    "context_consistency_max_abs_error": _f32(context_error),
                    "head_dimension": head_dimension,
                    "key_value_heads": key_value_heads,
                    "layer": layer,
                    "query_heads": query_heads,
                    "sequence_length": sequence_length,
                    "tensors": tensors,
                }
            )
        return profiles


def merge_attention_profile_samples(
    samples: Sequence[Sequence[Mapping[str, Any]]], headroom: float
) -> list[dict[str, Any]]:
    """Merge independently derived attention ranges into static layer scales."""

    if not samples:
        raise Qwen25CalibrationError("attention calibration has no samples")
    layer_count = len(samples[0])
    if any(len(sample) != layer_count for sample in samples):
        raise Qwen25CalibrationError("attention calibration layer counts differ")
    merged: list[dict[str, Any]] = []
    for layer_index in range(layer_count):
        rows = [sample[layer_index] for sample in samples]
        if any(int(row.get("layer", -1)) != layer_index for row in rows):
            raise Qwen25CalibrationError("attention calibration layer order differs")
        tensors: dict[str, Any] = {}
        for role in ATTENTION_TENSOR_ROLES:
            source_rows = [row["tensors"][role] for row in rows]
            dtypes = {str(row["quantization"]["dtype"]) for row in source_rows}
            source_dtypes = {str(row["source_dtype"]) for row in source_rows}
            if len(dtypes) != 1 or len(source_dtypes) != 1:
                raise Qwen25CalibrationError(
                    f"attention layer {layer_index} role {role!r} dtype differs"
                )
            minimum = min(float(row["minimum"]) for row in source_rows)
            maximum = max(float(row["maximum"]) for row in source_rows)
            absolute_maximum = max(abs(minimum), abs(maximum))
            dtype = next(iter(dtypes))
            if role == "softmax_probability":
                scale = _f32(1.0 / 32767.0)
                scale_source = "semantic_range"
            else:
                quantized_maximum = 127 if dtype == "int8" else 32767
                scale = _symmetric_scale(absolute_maximum, quantized_maximum, headroom)
                scale_source = "observed_absolute_maximum_with_headroom"
            shapes = [tuple(int(value) for value in row["shape"]) for row in source_rows]
            if len({len(shape) for shape in shapes}) != 1:
                raise Qwen25CalibrationError(
                    f"attention layer {layer_index} role {role!r} rank differs"
                )
            tensors[role] = {
                "absolute_maximum": _f32(absolute_maximum),
                "maximum": _f32(maximum),
                "minimum": _f32(minimum),
                "observed_element_count": sum(
                    int(row["observed_element_count"]) for row in source_rows
                ),
                "quantization": {
                    "dtype": dtype,
                    "scale": scale,
                    "scale_source": scale_source,
                    "zero_point": 0,
                },
                "shape": [max(values) for values in zip(*shapes, strict=True)],
                "source_dtype": next(iter(source_dtypes)),
            }
        first = rows[0]
        merged.append(
            {
                "calibration_sample_count": len(rows),
                "context_consistency_max_abs_error": _f32(
                    max(float(row["context_consistency_max_abs_error"]) for row in rows)
                ),
                "head_dimension": int(first["head_dimension"]),
                "key_value_heads": int(first["key_value_heads"]),
                "layer": layer_index,
                "query_heads": int(first["query_heads"]),
                "sequence_length": max(int(row["sequence_length"]) for row in rows),
                "tensors": tensors,
            }
        )
    return merged


def install_attention_calibration_hooks(
    model: Any, recorder: AttentionRangeRecorder
) -> list[Any]:
    """Capture Q/K/V projection outputs and the pre-o_proj PV context."""

    modules = dict(model.named_modules())
    handles: list[Any] = []
    layer_count = int(model.config.num_hidden_layers)
    rope_name = "model.rotary_emb"
    if rope_name not in modules:
        raise Qwen25CalibrationError(f"model is missing required module {rope_name!r}")

    def rope_hook(_module: Any, _arguments: tuple[Any, ...], output: Any) -> None:
        recorder.observe_position_embeddings(output)

    handles.append(modules[rope_name].register_forward_hook(rope_hook))
    for layer in range(layer_count):
        prefix = f"model.layers.{layer}.self_attn"
        for leaf, role in (
            ("q_proj", "query_projection"),
            ("k_proj", "key_projection"),
            ("v_proj", "value_projection"),
        ):
            name = f"{prefix}.{leaf}"
            if name not in modules:
                raise Qwen25CalibrationError(f"model is missing required module {name!r}")

            def output_hook(
                _module: Any,
                _arguments: tuple[Any, ...],
                output: Any,
                *,
                current_layer: int = layer,
                current_role: str = role,
            ) -> None:
                recorder.observe(current_layer, current_role, output)

            handles.append(modules[name].register_forward_hook(output_hook))

        output_name = f"{prefix}.o_proj"
        if output_name not in modules:
            raise Qwen25CalibrationError(
                f"model is missing required module {output_name!r}"
            )

        def input_hook(
            _module: Any,
            arguments: tuple[Any, ...],
            *,
            current_layer: int = layer,
        ) -> None:
            if not arguments:
                raise Qwen25CalibrationError(
                    f"attention layer {current_layer} o_proj received no input"
                )
            recorder.observe(current_layer, "context", arguments[0])

        handles.append(modules[output_name].register_forward_pre_hook(input_hook))
    return handles


def _layer_index(name: str) -> int | None:
    fields = name.split(".")
    try:
        position = fields.index("layers")
        return int(fields[position + 1])
    except (ValueError, IndexError):
        return None


def _configured_rope_theta(config: Any) -> float:
    direct = getattr(config, "rope_theta", None)
    rope_scaling = getattr(config, "rope_scaling", None)
    if direct is None and isinstance(rope_scaling, Mapping):
        direct = rope_scaling.get("rope_theta")
    try:
        result = float(10000.0 if direct is None else direct)
    except (TypeError, ValueError) as error:
        raise Qwen25CalibrationError("RoPE theta is invalid") from error
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen25CalibrationError("RoPE theta must be positive and finite")
    return result


def attention_static_scales(
    calibration: Mapping[str, Any], layer: int
) -> dict[str, float]:
    """Read one layer's compile-time constants for a static token producer."""

    attention = calibration.get("attention")
    if not isinstance(attention, Mapping):
        raise Qwen25CalibrationError("calibration has no attention section")
    if (
        attention.get("format") != ATTENTION_FORMAT
        or attention.get("format_version") != ATTENTION_FORMAT_VERSION
    ):
        raise Qwen25CalibrationError("attention calibration format is unsupported")
    contract = attention.get("execution_contract")
    if not isinstance(contract, Mapping) or contract.get("runtime_dynamic_scale") is not False:
        raise Qwen25CalibrationError("attention calibration must forbid dynamic scale")
    layers = attention.get("layers")
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise Qwen25CalibrationError("attention calibration has no layer table")
    selected = next(
        (
            item
            for item in layers
            if isinstance(item, Mapping) and item.get("layer") == layer
        ),
        None,
    )
    if selected is None:
        raise Qwen25CalibrationError(f"attention calibration layer {layer} is missing")
    tensors = selected.get("tensors")
    if not isinstance(tensors, Mapping) or set(tensors) != set(ATTENTION_TENSOR_ROLES):
        raise Qwen25CalibrationError(
            f"attention calibration layer {layer} tensor roles are incomplete"
        )
    result: dict[str, float] = {}
    for role in ATTENTION_TENSOR_ROLES:
        tensor = tensors[role]
        quantization = tensor.get("quantization") if isinstance(tensor, Mapping) else None
        if not isinstance(quantization, Mapping) or quantization.get("zero_point") != 0:
            raise Qwen25CalibrationError(
                f"attention calibration layer {layer} role {role!r} is invalid"
            )
        try:
            scale = float(quantization["scale"])
        except (KeyError, TypeError, ValueError) as error:
            raise Qwen25CalibrationError(
                f"attention calibration layer {layer} role {role!r} has no scale"
            ) from error
        if not math.isfinite(scale) or scale <= 0.0:
            raise Qwen25CalibrationError(
                f"attention calibration layer {layer} role {role!r} scale is invalid"
            )
        result[role] = scale
    return result


def _is_quantized_linear(name: str, module: Any) -> bool:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - CLI dependency error.
        raise Qwen25CalibrationError("PyTorch is required for calibration") from error
    fields = name.split(".")
    return (
        isinstance(module, torch.nn.Linear)
        and len(fields) >= 5
        and fields[0:2] == ["model", "layers"]
        and fields[-1] in _QUANTIZED_LINEAR_LEAVES
    )


def install_calibration_hooks(
    model: Any, recorder: ActivationRangeRecorder
) -> tuple[list[Any], tuple[str, ...]]:
    """Install hooks for all W4A8 Linear boundaries and key intermediates."""

    modules = dict(model.named_modules())
    handles: list[Any] = []
    quantized_linears: list[str] = []

    def add_input(module_name: str, role: str) -> None:
        module = modules[module_name]

        def hook(_module: Any, arguments: tuple[Any, ...]) -> None:
            if not arguments:
                raise Qwen25CalibrationError(
                    f"module {module_name!r} received no positional tensor input"
                )
            recorder.observe(f"{module_name}.input", role, arguments[0])

        handles.append(module.register_forward_pre_hook(hook))

    def add_output(module_name: str, role: str) -> None:
        module = modules[module_name]

        def hook(_module: Any, _arguments: tuple[Any, ...], output: Any) -> None:
            recorder.observe(f"{module_name}.output", role, output)

        handles.append(module.register_forward_hook(hook))

    for name, module in sorted(modules.items()):
        if _is_quantized_linear(name, module):
            quantized_linears.append(name)
            add_input(name, "quantized_linear_input")
            add_output(name, "quantized_linear_output")

    if not quantized_linears:
        raise Qwen25CalibrationError("model has no Qwen2.5 transformer Linear modules")

    fixed_outputs = {
        "model.embed_tokens": "embedding_output",
        "model.norm": "final_normalization_output",
        "lm_head": "logits",
    }
    for name, role in fixed_outputs.items():
        if name not in modules:
            raise Qwen25CalibrationError(f"model is missing required module {name!r}")
        add_output(name, role)

    layer_indices = sorted(
        {
            int(name.split(".")[2])
            for name in quantized_linears
            if name.startswith("model.layers.")
        }
    )
    for layer in layer_indices:
        prefix = f"model.layers.{layer}"
        required = {
            prefix: ("decoder_layer_input", "decoder_layer_output"),
            f"{prefix}.input_layernorm": (None, "input_normalization_output"),
            f"{prefix}.self_attn": (None, "attention_output"),
            f"{prefix}.post_attention_layernorm": (
                "post_attention_residual",
                "post_attention_normalization_output",
            ),
            f"{prefix}.mlp.act_fn": (None, "mlp_activation_output"),
            f"{prefix}.mlp": (None, "mlp_output"),
        }
        for name, (input_role, output_role) in required.items():
            if name not in modules:
                raise Qwen25CalibrationError(f"model is missing required module {name!r}")
            if input_role is not None:
                add_input(name, input_role)
            if output_role is not None:
                add_output(name, output_role)
    return handles, tuple(quantized_linears)


def remove_calibration_hooks(handles: Sequence[Any]) -> None:
    for handle in handles:
        handle.remove()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def attach_calibration_hash(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a SHA-256 over the canonical unhashed payload."""

    result = dict(document)
    result.pop("calibration_sha256", None)
    result["calibration_sha256"] = hashlib.sha256(_canonical_bytes(result)).hexdigest()
    return result


def verify_calibration_hash(document: Mapping[str, Any]) -> bool:
    expected = document.get("calibration_sha256")
    if not isinstance(expected, str):
        return False
    unhashed = dict(document)
    unhashed.pop("calibration_sha256", None)
    return expected == hashlib.sha256(_canonical_bytes(unhashed)).hexdigest()


def render_calibration(document: Mapping[str, Any]) -> str:
    return json.dumps(
        document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"


def write_calibration(document: Mapping[str, Any], output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=destination.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            temporary.write(render_calibration(document))
        Path(temporary_name).replace(destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _require_tf_2_18() -> None:
    active = os.environ.get("CONDA_DEFAULT_ENV")
    if active != REQUIRED_CONDA_ENV:
        raise Qwen25CalibrationError(
            f"calibration must run in conda environment {REQUIRED_CONDA_ENV!r}; "
            f"active environment is {active!r}"
        )


def _resolve_source(
    source: str,
    *,
    repository: str,
    allow_patterns: tuple[str, ...],
    local_files_only: bool,
) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve()
    if source != repository:
        raise Qwen25CalibrationError(
            f"calibration source must be {repository!r} or a local directory"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise Qwen25CalibrationError("huggingface_hub is required") from error
    try:
        return Path(
            snapshot_download(
                repo_id=source,
                allow_patterns=allow_patterns,
                local_files_only=local_files_only,
            )
        ).resolve()
    except Exception as error:
        raise Qwen25CalibrationError(f"cannot resolve model {source!r}: {error}") from error


def _validate_config(config: Any) -> None:
    if getattr(config, "model_type", None) != "qwen2":
        raise Qwen25CalibrationError("checkpoint model_type must be qwen2")
    for name, expected in _EXPECTED_GEOMETRY.items():
        observed = getattr(config, name, None)
        if observed != expected:
            raise Qwen25CalibrationError(
                f"checkpoint {name} must be {expected}, observed {observed!r}"
            )


def _snapshot_revision(model_dir: Path) -> str | None:
    if model_dir.parent.name == "snapshots":
        return model_dir.name
    return None


def chat_template_token_ids(encoded: Any) -> list[int]:
    """Normalize Transformers chat-template output to one flat token list."""

    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise Qwen25CalibrationError("chat template result has no input_ids")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise Qwen25CalibrationError("chat template did not return a token sequence")
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise Qwen25CalibrationError(
                "chat template returned more than one token sequence"
            )
        encoded = encoded[0]
    try:
        result = [int(value) for value in encoded]
    except (TypeError, ValueError) as error:
        raise Qwen25CalibrationError("chat template returned invalid token IDs") from error
    if not result:
        raise Qwen25CalibrationError("chat template returned no token IDs")
    return result


def normalize_calibration_messages(
    messages: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, str]]:
    """Validate one causal ChatML transcript used to derive static scales."""

    if messages is None:
        return [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": DEFAULT_PROMPT},
        ]
    if isinstance(messages, (str, bytes)) or not messages:
        raise Qwen25CalibrationError(
            "calibration messages must be a non-empty JSON array"
        )
    normalized: list[dict[str, str]] = []
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise Qwen25CalibrationError(
                f"calibration message {index} must contain only role and content"
            )
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if index != 0:
                raise Qwen25CalibrationError(
                    "the optional system calibration message must be first"
                )
            expected = "user"
        elif role != expected:
            raise Qwen25CalibrationError(
                f"calibration message {index} must have role {expected!r}"
            )
        else:
            expected = "assistant" if role == "user" else "user"
        if not isinstance(content, str) or not content.strip():
            raise Qwen25CalibrationError(
                f"calibration message {index} content must be non-empty text"
            )
        normalized.append({"role": str(role), "content": content})
    if normalized[-1]["role"] != "user":
        raise Qwen25CalibrationError(
            "calibration transcript must end with user before generation prompt"
        )
    return normalized


def load_calibration_messages(path: str | Path) -> list[dict[str, str]]:
    """Load and validate a UTF-8 JSON ChatML transcript."""

    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25CalibrationError(
            f"cannot read calibration messages {source}: {error}"
        ) from error
    return normalize_calibration_messages(document)


def normalize_calibration_corpus(
    document: Any,
) -> list[list[dict[str, str]]]:
    """Normalize one legacy transcript or a versioned transcript corpus."""

    if document is None:
        return [normalize_calibration_messages(None)]
    if isinstance(document, Mapping):
        if set(document) != {"format", "samples"}:
            raise Qwen25CalibrationError(
                "calibration corpus must contain only format and samples"
            )
        if document.get("format") != CALIBRATION_CORPUS_FORMAT:
            raise Qwen25CalibrationError(
                "unsupported calibration corpus format: "
                f"{document.get('format')!r}"
            )
        samples = document.get("samples")
        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise Qwen25CalibrationError(
                "calibration corpus samples must be a non-empty JSON array"
            )
        if not samples:
            raise Qwen25CalibrationError("calibration corpus must not be empty")
        return [normalize_calibration_messages(sample) for sample in samples]
    if isinstance(document, Sequence) and not isinstance(document, (str, bytes)):
        if document and isinstance(document[0], Mapping):
            return [normalize_calibration_messages(document)]
        if document:
            return [normalize_calibration_messages(sample) for sample in document]
    return [normalize_calibration_messages(document)]


def load_calibration_corpus(path: str | Path) -> list[list[dict[str, str]]]:
    """Load one legacy transcript or a versioned UTF-8 JSON corpus."""

    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25CalibrationError(
            f"cannot read calibration messages {source}: {error}"
        ) from error
    return normalize_calibration_corpus(document)


def calibrate(
    model_source: str = MODEL_REPOSITORY,
    *,
    tokenizer_source: str = TOKENIZER_REPOSITORY,
    local_files_only: bool = False,
    headroom: float = DEFAULT_HEADROOM,
    messages: Any = None,
) -> dict[str, Any]:
    """Run static-scale CPU calibration sequences and return one manifest."""

    _require_tf_2_18()
    model_dir = _resolve_source(
        model_source,
        repository=MODEL_REPOSITORY,
        allow_patterns=("config.json", "model.safetensors"),
        local_files_only=local_files_only,
    )
    tokenizer_dir = _resolve_source(
        tokenizer_source,
        repository=TOKENIZER_REPOSITORY,
        allow_patterns=(
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ),
        local_files_only=local_files_only,
    )
    config_path = model_dir / "config.json"
    weight_paths = sorted(model_dir.glob("*.safetensors"))
    if not config_path.is_file() or not weight_paths:
        raise Qwen25CalibrationError("AWQ checkpoint is missing config or safetensors weights")

    try:
        import torch
        import transformers
        from transformers import AutoTokenizer
        from transformers.utils import logging as transformers_logging
    except ImportError as error:
        raise Qwen25CalibrationError("PyTorch and Transformers are required") from error

    transformers_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    calibration_corpus = normalize_calibration_corpus(messages)
    prompt_token_id_samples = [
        chat_template_token_ids(
            tokenizer.apply_chat_template(
                sample,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        )
        for sample in calibration_corpus
    ]

    from compiler.examples.qwen3_int8.chat_python_worker import load_awq_model

    model = load_awq_model(
        model_dir,
        torch,
        torch.device("cpu"),
        dtype=torch.float32,
    )
    _validate_config(model.config)
    model.to(torch.device("cpu"))
    model.eval()
    # Static W4A8 parameters are used for both sequential prompt prefill and
    # M=1 decode.  Calibrating only the last prompt row clips earlier rows and
    # corrupts the KV cache before the first generated token is evaluated.
    recorder = ActivationRangeRecorder(decode_position_only=False)
    handles, quantized_linears = install_calibration_hooks(model, recorder)
    attention_profile_samples: list[list[dict[str, Any]]] = []
    token_ids: list[int] = []
    token_texts: list[str] = []
    try:
        with torch.inference_mode():
            for prompt_token_ids in prompt_token_id_samples:
                attention_recorder = AttentionRangeRecorder()
                attention_handles = install_attention_calibration_hooks(
                    model, attention_recorder
                )
                try:
                    output = model(
                        input_ids=torch.tensor([prompt_token_ids], dtype=torch.long),
                        use_cache=False,
                        return_dict=True,
                    )
                finally:
                    remove_calibration_hooks(attention_handles)
                attention_profile_samples.append(
                    attention_recorder.layer_profiles(model.config, headroom)
                )
                token_id = int(torch.argmax(output.logits[0, -1]).item())
                token_text = tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                token_ids.append(token_id)
                token_texts.append(token_text)
                del output
    finally:
        remove_calibration_hooks(handles)

    attention_layers = merge_attention_profile_samples(
        attention_profile_samples, headroom
    )
    expected_linear_count = _EXPECTED_GEOMETRY["num_hidden_layers"] * len(
        _QUANTIZED_LINEAR_LEAVES
    )
    if len(quantized_linears) != expected_linear_count:
        raise Qwen25CalibrationError(
            f"expected {expected_linear_count} quantized Linears, "
            f"observed {len(quantized_linears)}"
        )
    expected_linear_boundaries = {
        f"{name}.{boundary}"
        for name in quantized_linears
        for boundary in ("input", "output")
    }
    missing = sorted(expected_linear_boundaries - recorder.names)
    if missing:
        raise Qwen25CalibrationError(
            "forward did not execute every quantized Linear boundary: " + ", ".join(missing)
        )

    source_files = [config_path, *weight_paths]
    document: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "tool_version": TOOL_VERSION,
        "model": {
            "architecture": "Qwen2ForCausalLM",
            "config_sha256": _sha256(config_path),
            "geometry": dict(sorted(_EXPECTED_GEOMETRY.items())),
            "repository": MODEL_REPOSITORY,
            "revision": _snapshot_revision(model_dir),
            "source_files": [
                {
                    "name": path.name,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in source_files
            ],
        },
        "prompt": {
            "chat_template": "tokenizer.apply_chat_template(add_generation_prompt=True)",
            "messages": calibration_corpus[0],
            "role": calibration_corpus[0][-1]["role"],
            "system": next(
                (
                    message["content"]
                    for message in calibration_corpus[0]
                    if message["role"] == "system"
                ),
                "",
            ),
            "text": calibration_corpus[0][-1]["content"],
            "token_ids": prompt_token_id_samples[0],
            "utf8_hex": calibration_corpus[0][-1]["content"].encode("utf-8").hex(),
        },
        "prompts": [
            {
                "messages": sample,
                "role": sample[-1]["role"],
                "text": sample[-1]["content"],
                "token_count": len(prompt_token_ids),
                "token_ids": prompt_token_ids,
                "utf8_hex": sample[-1]["content"].encode("utf-8").hex(),
            }
            for sample, prompt_token_ids in zip(
                calibration_corpus, prompt_token_id_samples, strict=True
            )
        ],
        "method": {
            "activation_dtype": "int8",
            "checkpoint_quantization": "awq_affine_int4_group128",
            "calibration_samples": len(calibration_corpus),
            "calibration_message_count": sum(map(len, calibration_corpus)),
            "calibration_user_turns": sum(
                message["role"] == "user"
                for sample in calibration_corpus
                for message in sample
            ),
            "position_selection": "all_prompt_positions_for_prefill_and_m1_decode",
            "device": "cpu",
            "headroom": headroom,
            "model_dtype": "float32_dequantized_from_awq_codes",
            "quantization": "symmetric_per_tensor",
            "range": "absolute_maximum",
            "channel_statistics": (
                "linear_input_and_output_minmax_with_symmetric_int8_candidate"
            ),
            "rounding": "nearest_even",
            "target_max": TARGET_MAX,
            "target_min": TARGET_MIN,
            "zero_point": 0,
        },
        "runtime": {
            "conda_environment": REQUIRED_CONDA_ENV,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "coverage": {
            "attention_layer_count": len(attention_layers),
            "attention_tensor_count": sum(
                len(layer["tensors"]) for layer in attention_layers
            ),
            "quantized_linear_count": len(quantized_linears),
            "quantized_linear_names": list(quantized_linears),
            "tensor_count": len(recorder.names),
        },
        "tensors": recorder.tensor_profiles(headroom),
        "attention": {
            "format": ATTENTION_FORMAT,
            "format_version": ATTENTION_FORMAT_VERSION,
            "execution_contract": {
                "calibration_scope": "all_prompt_positions_causal_attention",
                "runtime_dynamic_scale": False,
                "scale_binding": "compile_time_constant_per_layer_and_tensor_role",
            },
            "layers": attention_layers,
            "rope": {
                "scaling": None,
                "theta": _f32(_configured_rope_theta(model.config)),
            },
        },
        "reference_first_token": {
            "decode": "greedy_argmax",
            "id": token_ids[0],
            "text": token_texts[0],
            "utf8_hex": token_texts[0].encode("utf-8").hex(),
        },
        "reference_first_tokens": [
            {
                "decode": "greedy_argmax",
                "id": token_id,
                "text": token_text,
                "utf8_hex": token_text.encode("utf-8").hex(),
            }
            for token_id, token_text in zip(token_ids, token_texts, strict=True)
        ],
    }
    return attach_calibration_hash(document)


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_REPOSITORY)
    parser.add_argument("--tokenizer", default=TOKENIZER_REPOSITORY)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM)
    parser.add_argument(
        "--messages-json",
        type=Path,
        help=(
            "one transcript, or a transformer_npu.qwen25_calibration_corpus.v1 "
            "document containing independent transcripts"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        document = calibrate(
            arguments.model,
            tokenizer_source=arguments.tokenizer,
            local_files_only=arguments.local_files_only,
            headroom=arguments.headroom,
            messages=(
                load_calibration_corpus(arguments.messages_json)
                if arguments.messages_json is not None
                else None
            ),
        )
        write_calibration(document, arguments.output)
    except Qwen25CalibrationError as error:
        print(f"qwen25_w4a8_calibration: {error}", file=sys.stderr)
        return 2
    token = document["reference_first_token"]
    coverage = document["coverage"]
    print(
        "QWEN25_W4A8_CALIBRATION_PASS "
        f"linears={coverage['quantized_linear_count']} "
        f"tensors={coverage['tensor_count']} "
        f"token_id={token['id']} "
        f"token_utf8_hex={token['utf8_hex']} "
        f"sha256={document['calibration_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ATTENTION_FORMAT",
    "ATTENTION_FORMAT_VERSION",
    "ATTENTION_TENSOR_ROLES",
    "CALIBRATION_CORPUS_FORMAT",
    "DEFAULT_HEADROOM",
    "DEFAULT_PROMPT",
    "DEFAULT_SYSTEM_PROMPT",
    "FORMAT",
    "FORMAT_VERSION",
    "MODEL_REPOSITORY",
    "TOKENIZER_REPOSITORY",
    "ActivationRangeRecorder",
    "AttentionRangeRecorder",
    "Qwen25CalibrationError",
    "attach_calibration_hash",
    "attention_static_scales",
    "calibrate",
    "chat_template_token_ids",
    "install_attention_calibration_hooks",
    "install_calibration_hooks",
    "load_calibration_messages",
    "load_calibration_corpus",
    "merge_attention_profile_samples",
    "normalize_calibration_corpus",
    "normalize_calibration_messages",
    "remove_calibration_hooks",
    "render_calibration",
    "symmetric_int8_scale",
    "verify_calibration_hash",
    "write_calibration",
]
