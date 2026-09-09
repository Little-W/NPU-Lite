#!/usr/bin/env python3
"""Calibrate the static LFM2 W4A8 graph from its native GGUF weights.

This program is a host-side compiler tool.  It executes the published LFM2
decode equations with the checkpoint's native Q4_0/Q6_K values, records the
absolute range at every named graph boundary, and emits the fixed symmetric
INT8 scales consumed by the target compiler.  None of this code is linked into
the generated bare-metal application.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import lfm2_gguf


FORMAT = "lfm2_w4a8_static_calibration_v1"
DEFAULT_PROMPT = "你好"
DEFAULT_HEADROOM = 1.05


class LFM2CalibrationError(ValueError):
    """The checkpoint or requested calibration run is unsupported."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def symmetric_int8_scale(maximum: float, headroom: float) -> float:
    """Return a finite binary32 scale for a symmetric signed INT8 tensor."""

    if not math.isfinite(maximum) or maximum < 0.0:
        raise LFM2CalibrationError("activation maximum must be finite and non-negative")
    if not math.isfinite(headroom) or headroom < 1.0:
        raise LFM2CalibrationError("calibration headroom must be finite and >= 1")
    # A zero tensor still needs a legal non-zero quantization scale.
    value = max(maximum * headroom / 127.0, 2.0**-24)
    result = _f32(value)
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2CalibrationError("activation scale is not representable as binary32")
    return result


def _build_tokenizer(model: lfm2_gguf.GGUFModel):
    try:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    except ImportError as error:
        raise LFM2CalibrationError(
            "the host calibration tool requires the Python tokenizers package"
        ) from error

    tokens = model.metadata.get("tokenizer.ggml.tokens")
    merges_raw = model.metadata.get("tokenizer.ggml.merges")
    token_types = model.metadata.get("tokenizer.ggml.token_type")
    if not isinstance(tokens, list) or not isinstance(merges_raw, list):
        raise LFM2CalibrationError("GGUF does not contain a BPE tokenizer")
    if not isinstance(token_types, list) or len(token_types) != len(tokens):
        raise LFM2CalibrationError("GGUF tokenizer type table is malformed")
    vocab = {str(token): index for index, token in enumerate(tokens)}
    if len(vocab) != len(tokens):
        raise LFM2CalibrationError("GGUF tokenizer contains duplicate tokens")
    merges: list[tuple[str, str]] = []
    for index, value in enumerate(merges_raw):
        fields = str(value).split(" ")
        if len(fields) != 2:
            raise LFM2CalibrationError(
                f"GGUF tokenizer merge {index} does not contain two symbols"
            )
        merges.append((fields[0], fields[1]))
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [
            AddedToken(
                str(token),
                single_word=False,
                lstrip=False,
                rstrip=False,
                normalized=False,
                special=True,
            )
            for token, token_type in zip(tokens, token_types)
            if token_type == 3
        ]
    )
    return tokenizer


def encode_chat_prompt(model: lfm2_gguf.GGUFModel, prompt: str) -> list[int]:
    """Encode one user turn using the checkpoint's native chat markers."""

    if not isinstance(prompt, str) or not prompt:
        raise LFM2CalibrationError("calibration prompt must be a non-empty string")
    tokenizer = _build_tokenizer(model)
    bos = int(model.metadata.get("tokenizer.ggml.bos_token_id", 1))
    text = (
        "<|im_start|>user\n"
        + prompt
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    encoded = tokenizer.encode(text, add_special_tokens=False).ids
    return [bos, *(int(value) for value in encoded)]


class NativeGGUFWeights:
    """Decode only the tensors needed by the current reference operation."""

    def __init__(
        self,
        path: str | Path,
        model: lfm2_gguf.GGUFModel,
        device: torch.device,
    ) -> None:
        self.path = Path(path)
        self.model = model
        self.device = device

    def f32(self, name: str, shape: Sequence[int]) -> torch.Tensor:
        tensor = self.model.tensor(name)
        if tensor.ggml_type != lfm2_gguf.GGML_TYPE_F32:
            raise LFM2CalibrationError(f"tensor {name!r} is not F32")
        raw = lfm2_gguf.read_tensor_bytes(self.path, self.model, name)
        values = np.frombuffer(raw, dtype="<f4").copy().reshape(tuple(shape))
        return torch.from_numpy(values).to(self.device)

    def q4(self, name: str) -> torch.Tensor:
        tensor = self.model.tensor(name)
        if tensor.ggml_type != lfm2_gguf.GGML_TYPE_Q4_0 or len(tensor.dimensions) != 2:
            raise LFM2CalibrationError(f"tensor {name!r} is not a Q4_0 matrix")
        k, n = (int(value) for value in tensor.dimensions)
        raw = lfm2_gguf.read_tensor_bytes(self.path, self.model, name)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, k // 32, 18)
        scales = blocks[:, :, :2].copy().reshape(-1, 2).view("<f2").astype(np.float32)
        scales = scales.reshape(n, k // 32, 1)
        packed = blocks[:, :, 2:]
        low = (packed & 0x0F).astype(np.int8) - 8
        high = (packed >> 4).astype(np.int8) - 8
        values = np.concatenate((low, high), axis=2).astype(np.float32)
        weights = (values * scales).reshape(n, k)
        return torch.from_numpy(weights).to(self.device)

    def q6_rows(self, name: str, first: int, count: int) -> torch.Tensor:
        tensor = self.model.tensor(name)
        if tensor.ggml_type != lfm2_gguf.GGML_TYPE_Q6_K or len(tensor.dimensions) != 2:
            raise LFM2CalibrationError(f"tensor {name!r} is not a Q6_K matrix")
        k, n = (int(value) for value in tensor.dimensions)
        if first < 0 or count < 1 or first + count > n:
            raise LFM2CalibrationError("Q6_K row range is outside the tensor")
        blocks_per_row = k // 256
        row_bytes = blocks_per_row * 210
        with self.path.open("rb") as stream:
            stream.seek(self.model.data_offset + tensor.offset + first * row_bytes)
            raw = stream.read(count * row_bytes)
        if len(raw) != count * row_bytes:
            raise LFM2CalibrationError(f"tensor {name!r} row read is truncated")
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(count, blocks_per_row, 210)
        ql = blocks[:, :, :128]
        qh = blocks[:, :, 128:192]
        values = np.empty((count, blocks_per_row, 256), dtype=np.int8)
        for half in range(2):
            ql_half = ql[:, :, half * 64 : (half + 1) * 64]
            qh_half = qh[:, :, half * 32 : (half + 1) * 32]
            base = half * 128
            values[:, :, base : base + 32] = (
                (ql_half[:, :, :32] & 0x0F) | ((qh_half & 0x03) << 4)
            ).astype(np.int8) - 32
            values[:, :, base + 32 : base + 64] = (
                (ql_half[:, :, 32:] & 0x0F) | (((qh_half >> 2) & 0x03) << 4)
            ).astype(np.int8) - 32
            values[:, :, base + 64 : base + 96] = (
                (ql_half[:, :, :32] >> 4) | (((qh_half >> 4) & 0x03) << 4)
            ).astype(np.int8) - 32
            values[:, :, base + 96 : base + 128] = (
                (ql_half[:, :, 32:] >> 4) | (((qh_half >> 6) & 0x03) << 4)
            ).astype(np.int8) - 32
        native_scales = blocks[:, :, 192:208].copy().view(np.int8).astype(np.float32)
        delta = blocks[:, :, 208:210].copy().reshape(-1, 2).view("<f2").astype(np.float32)
        delta = delta.reshape(count, blocks_per_row, 1)
        scales = np.repeat(native_scales * delta, 16, axis=2)
        weights = (values.astype(np.float32) * scales).reshape(count, k)
        return torch.from_numpy(weights).to(self.device)


class RangeRecorder:
    def __init__(self) -> None:
        self.maxima: dict[str, float] = {}
        self.linear_input_maxima: dict[str, float] = {}

    @staticmethod
    def _maximum(value: torch.Tensor) -> float:
        if value.numel() == 0:
            raise LFM2CalibrationError("cannot calibrate an empty tensor")
        maximum = float(torch.amax(torch.abs(value.detach())).cpu())
        if not math.isfinite(maximum):
            raise LFM2CalibrationError("reference graph produced NaN or infinity")
        return maximum

    def activation(self, name: str, value: torch.Tensor) -> torch.Tensor:
        maximum = self._maximum(value)
        self.maxima[name] = max(self.maxima.get(name, 0.0), maximum)
        return value

    def linear_input(self, name: str, value: torch.Tensor) -> torch.Tensor:
        maximum = self._maximum(value)
        self.linear_input_maxima[name] = max(
            self.linear_input_maxima.get(name, 0.0), maximum
        )
        return value


class _NoopRecorder:
    """Keep the native reference equations usable outside calibration.

    The chat reference needs the same float32 GGUF execution graph as the
    calibration tool, but collecting an absolute maximum after every graph
    boundary would add unnecessary device synchronizations.  This recorder
    deliberately has the small common interface used by ``LFM2Reference``;
    it does not alter tensors or model equations.
    """

    @staticmethod
    def activation(_name: str, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def linear_input(_name: str, value: torch.Tensor) -> torch.Tensor:
        return value


class LFM2Reference:
    def __init__(self, path: str | Path, *, device: str = "auto") -> None:
        self.path = Path(path)
        self.model = lfm2_gguf.read_gguf(self.path)
        if self.model.metadata.get("general.architecture") != "lfm2":
            raise LFM2CalibrationError("GGUF architecture must be lfm2")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise LFM2CalibrationError("CUDA calibration was requested but is unavailable")
        self.weights = NativeGGUFWeights(self.path, self.model, self.device)
        self.hidden = int(self.model.metadata["lfm2.embedding_length"])
        self.ffn = int(self.model.metadata["lfm2.feed_forward_length"])
        self.layers = int(self.model.metadata["lfm2.block_count"])
        self.heads = int(self.model.metadata["lfm2.attention.head_count"])
        self.head_dim = self.hidden // self.heads
        self.epsilon = float(
            self.model.metadata["lfm2.attention.layer_norm_rms_epsilon"]
        )
        self.rope_base = float(self.model.metadata["lfm2.rope.freq_base"])
        kv = self.model.metadata["lfm2.attention.head_count_kv"]
        if not isinstance(kv, list) or len(kv) != self.layers:
            raise LFM2CalibrationError("per-layer KV-head metadata is malformed")
        self.kv_heads = [int(value) for value in kv]
        torch.backends.cuda.matmul.allow_tf32 = False

    @staticmethod
    def _rms_norm(
        value: torch.Tensor, gamma: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        variance = torch.mean(value.float() * value.float(), dim=-1, keepdim=True)
        return value * torch.rsqrt(variance + epsilon) * gamma

    def _linear(
        self,
        recorder: RangeRecorder | _NoopRecorder,
        name: str,
        value: torch.Tensor,
    ) -> torch.Tensor:
        recorder.linear_input(name, value)
        weight = self.weights.q4(name)
        result = torch.matmul(value, weight.transpose(0, 1))
        del weight
        return result

    def _rope(self, value: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        frequencies = 1.0 / (
            self.rope_base
            ** (
                torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
                / self.head_dim
            )
        )
        angles = positions.float().unsqueeze(1) * frequencies.unsqueeze(0)
        cosine = torch.cat((torch.cos(angles), torch.cos(angles)), dim=-1)
        sine = torch.cat((torch.sin(angles), torch.sin(angles)), dim=-1)
        first, second = torch.chunk(value, 2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return value * cosine.unsqueeze(1) + rotated * sine.unsqueeze(1)

    def _shortconv(
        self,
        layer: int,
        value: torch.Tensor,
        recorder: RangeRecorder | _NoopRecorder,
    ) -> torch.Tensor:
        prefix = f"blk.{layer}.shortconv"
        projection_name = f"{prefix}.in_proj.weight"
        projected = recorder.activation(
            f"layer_{layer}_shortconv_in_proj",
            self._linear(recorder, projection_name, value),
        )
        b_gate, c_gate, x_gate = torch.chunk(projected, 3, dim=-1)
        gated = recorder.activation(
            f"layer_{layer}_shortconv_input_gate", b_gate * x_gate
        )
        conv = self.weights.f32(f"{prefix}.conv.weight", (self.hidden, 3))
        source = gated.transpose(0, 1).unsqueeze(0)
        filtered = torch.nn.functional.conv1d(
            source,
            conv.unsqueeze(1),
            padding=2,
            groups=self.hidden,
        )[:, :, : value.shape[0]].squeeze(0).transpose(0, 1)
        recorder.activation(f"layer_{layer}_shortconv_state_update", gated)
        recorder.activation(f"layer_{layer}_shortconv_depthwise", filtered)
        recorder.activation(f"layer_{layer}_shortconv_conv_requantize", filtered)
        output_gate = recorder.activation(
            f"layer_{layer}_shortconv_output_gate", c_gate * filtered
        )
        recorder.activation(
            f"layer_{layer}_shortconv_output_requantize", output_gate
        )
        output = self._linear(
            recorder, f"{prefix}.out_proj.weight", output_gate
        )
        del conv, projected, b_gate, c_gate, x_gate, gated, source, filtered
        return recorder.activation(f"layer_{layer}_shortconv_out_proj", output)

    def _attention(
        self,
        layer: int,
        value: torch.Tensor,
        positions: torch.Tensor,
        recorder: RangeRecorder | _NoopRecorder,
    ) -> torch.Tensor:
        prefix = f"blk.{layer}"
        kv_heads = self.kv_heads[layer]
        if kv_heads <= 0 or self.heads % kv_heads:
            raise LFM2CalibrationError(f"layer {layer} has invalid KV head count")
        query = recorder.activation(
            f"layer_{layer}_query_projection",
            self._linear(recorder, f"{prefix}.attn_q.weight", value),
        ).reshape(value.shape[0], self.heads, self.head_dim)
        key = recorder.activation(
            f"layer_{layer}_key_projection",
            self._linear(recorder, f"{prefix}.attn_k.weight", value),
        ).reshape(value.shape[0], kv_heads, self.head_dim)
        values = recorder.activation(
            f"layer_{layer}_value_projection",
            self._linear(recorder, f"{prefix}.attn_v.weight", value),
        ).reshape(value.shape[0], kv_heads, self.head_dim)
        query_gamma = self.weights.f32(
            f"{prefix}.attn_q_norm.weight", (self.head_dim,)
        )
        key_gamma = self.weights.f32(
            f"{prefix}.attn_k_norm.weight", (self.head_dim,)
        )
        query = recorder.activation(
            f"layer_{layer}_query_norm",
            self._rms_norm(query, query_gamma, self.epsilon),
        )
        key = recorder.activation(
            f"layer_{layer}_key_norm",
            self._rms_norm(key, key_gamma, self.epsilon),
        )
        query = recorder.activation(
            f"layer_{layer}_query_rope", self._rope(query, positions)
        )
        key = recorder.activation(
            f"layer_{layer}_key_rope", self._rope(key, positions)
        )
        recorder.activation(f"layer_{layer}_kv_append", torch.cat((key, values), dim=1))
        groups = self.heads // kv_heads
        key_heads = torch.repeat_interleave(key, groups, dim=1)
        value_heads = torch.repeat_interleave(values, groups, dim=1)
        scores = torch.einsum("thd,shd->hts", query, key_heads)
        scores = scores * (self.head_dim**-0.5)
        causal = torch.triu(
            torch.ones(
                value.shape[0], value.shape[0], device=self.device, dtype=torch.bool
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
        finite_scores = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores))
        recorder.activation(f"layer_{layer}_attention_scores", finite_scores)
        probabilities = torch.softmax(scores, dim=-1)
        recorder.activation(f"layer_{layer}_attention_softmax", probabilities)
        context = torch.einsum("hts,shd->thd", probabilities, value_heads)
        context = recorder.activation(
            f"layer_{layer}_attention_values", context.reshape(value.shape[0], self.hidden)
        )
        output = self._linear(
            recorder, f"{prefix}.attn_output.weight", context
        )
        del query_gamma, key_gamma, key_heads, value_heads, scores, causal
        return recorder.activation(f"layer_{layer}_attention_output", output)

    @torch.inference_mode()
    def _evaluate(
        self,
        token_ids: Sequence[int],
        *,
        headroom: float = DEFAULT_HEADROOM,
        vocabulary_chunk: int = 2048,
        collect_profile: bool,
    ) -> tuple[dict[str, Any] | None, int]:
        """Execute the native GGUF graph once and select its final Argmax.

        ``calibrate()`` and the host reference chat share this implementation
        so they cannot drift in tokenizer-independent model math.  The chat
        path disables range collection only; it still loads the checkpoint's
        Q4_0/Q6_K tensors and executes every published LFM2 equation.
        """

        if not token_ids:
            raise LFM2CalibrationError("calibration requires at least one token")
        vocab = int(self.model.metadata["lfm2.vocab_size"])
        if any(token < 0 or token >= vocab for token in token_ids):
            raise LFM2CalibrationError("calibration token is outside the vocabulary")
        if vocabulary_chunk < 16:
            raise LFM2CalibrationError("vocabulary chunk must be at least 16")
        recorder: RangeRecorder | _NoopRecorder
        recorder = RangeRecorder() if collect_profile else _NoopRecorder()
        token_tensor = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        embedding_rows = self.weights.q6_rows(
            "token_embd.weight", 0, vocab
        ) if vocab <= vocabulary_chunk else None
        if embedding_rows is None:
            rows = [
                self.weights.q6_rows("token_embd.weight", int(token), 1)
                for token in token_ids
            ]
            value = torch.cat(rows, dim=0)
        else:
            value = embedding_rows.index_select(0, token_tensor)
        del embedding_rows, token_tensor
        recorder.activation("token_embedding", value)
        positions = torch.arange(value.shape[0], device=self.device)

        for layer in range(self.layers):
            prefix = f"blk.{layer}"
            residual = value
            gamma = self.weights.f32(f"{prefix}.attn_norm.weight", (self.hidden,))
            normalized = recorder.activation(
                f"layer_{layer}_mixer_norm",
                self._rms_norm(value, gamma, self.epsilon),
            )
            if self.kv_heads[layer] == 0:
                mixed = self._shortconv(layer, normalized, recorder)
            else:
                mixed = self._attention(layer, normalized, positions, recorder)
            value = recorder.activation(
                f"layer_{layer}_mixer_residual", residual + mixed
            )
            residual = value
            ffn_gamma = self.weights.f32(
                f"{prefix}.ffn_norm.weight", (self.hidden,)
            )
            normalized = recorder.activation(
                f"layer_{layer}_ffn_norm",
                self._rms_norm(value, ffn_gamma, self.epsilon),
            )
            gate = recorder.activation(
                f"layer_{layer}_ffn_gate",
                self._linear(recorder, f"{prefix}.ffn_gate.weight", normalized),
            )
            up = recorder.activation(
                f"layer_{layer}_ffn_up",
                self._linear(recorder, f"{prefix}.ffn_up.weight", normalized),
            )
            silu = recorder.activation(
                f"layer_{layer}_ffn_silu", torch.nn.functional.silu(gate)
            )
            multiplied = recorder.activation(
                f"layer_{layer}_ffn_multiply", silu * up
            )
            down = recorder.activation(
                f"layer_{layer}_ffn_down",
                self._linear(recorder, f"{prefix}.ffn_down.weight", multiplied),
            )
            value = recorder.activation(
                f"layer_{layer}_ffn_residual", residual + down
            )
            del gamma, normalized, mixed, ffn_gamma, gate, up, silu, multiplied, down
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        final_gamma = self.weights.f32("token_embd_norm.weight", (self.hidden,))
        value = recorder.activation(
            "final_norm", self._rms_norm(value, final_gamma, self.epsilon)
        )
        recorder.linear_input("token_embd.weight", value[-1:])
        best_value = -float("inf")
        best_token = 0
        best_value_tensor: torch.Tensor | None = None
        best_token_tensor: torch.Tensor | None = None
        logit_maximum = 0.0
        final_value = value[-1:]
        for first in range(0, vocab, vocabulary_chunk):
            count = min(vocabulary_chunk, vocab - first)
            weight = self.weights.q6_rows("token_embd.weight", first, count)
            logits = torch.matmul(final_value, weight.transpose(0, 1)).reshape(-1)
            local_value, local_index = torch.max(logits, dim=0)
            if collect_profile:
                candidate = float(local_value.cpu())
                if candidate > best_value:
                    best_value = candidate
                    best_token = first + int(local_index.cpu())
                logit_maximum = max(
                    logit_maximum, float(torch.amax(torch.abs(logits)).cpu())
                )
            else:
                candidate_token = local_index + first
                if best_value_tensor is None:
                    best_value_tensor = local_value
                    best_token_tensor = candidate_token
                else:
                    better = local_value > best_value_tensor
                    best_value_tensor = torch.maximum(best_value_tensor, local_value)
                    assert best_token_tensor is not None
                    best_token_tensor = torch.where(
                        better, candidate_token, best_token_tensor
                    )
            del weight, logits
        if not collect_profile:
            assert best_token_tensor is not None
            best_token = int(best_token_tensor.cpu())
            return None, best_token

        assert isinstance(recorder, RangeRecorder)
        recorder.maxima["language_model_head"] = logit_maximum
        recorder.maxima["next_token"] = float(best_token)

        activation_scales = {
            name: symmetric_int8_scale(maximum, headroom)
            for name, maximum in sorted(recorder.maxima.items())
            if name != "next_token"
        }
        linear_input_scales = {
            name: symmetric_int8_scale(maximum, headroom)
            for name, maximum in sorted(recorder.linear_input_maxima.items())
        }
        result = {
            "format": FORMAT,
            "format_version": 1,
            "model": {
                "source": str(self.path),
                "source_sha256": _sha256(self.path),
                "name": self.model.metadata.get("general.name"),
            },
            "method": {
                "reference": "native_gguf_q4_0_q6_k_float32_equations",
                "range": "absolute_maximum",
                "quantization": "symmetric_int8_zero_point_0",
                "headroom": headroom,
                "target_min": -127,
                "target_max": 127,
                "target_runtime_vector_math": False,
            },
            "calibration_tokens": [int(value) for value in token_ids],
            "activation_maxima": dict(sorted(recorder.maxima.items())),
            "activation_scales": activation_scales,
            "linear_input_maxima": dict(sorted(recorder.linear_input_maxima.items())),
            "linear_input_scales": linear_input_scales,
            "reference_next_token_id": best_token,
        }
        return result, best_token

    def calibrate(
        self,
        token_ids: Sequence[int],
        *,
        headroom: float = DEFAULT_HEADROOM,
        vocabulary_chunk: int = 2048,
    ) -> tuple[dict[str, Any], int]:
        """Collect calibration ranges and the native final-token Argmax."""

        profile, token = self._evaluate(
            token_ids,
            headroom=headroom,
            vocabulary_chunk=vocabulary_chunk,
            collect_profile=True,
        )
        assert profile is not None
        return profile, token

    def predict_next_token(
        self,
        token_ids: Sequence[int],
        *,
        vocabulary_chunk: int = 2048,
    ) -> int:
        """Return the native GGUF float32 greedy next-token prediction.

        This is intentionally a reference path: it recomputes the retained
        causal prefix, does not use CModel or generated NPU instructions, and
        does not synthesize a response from text rules.
        """

        _profile, token = self._evaluate(
            token_ids,
            vocabulary_chunk=vocabulary_chunk,
            collect_profile=False,
        )
        return token


def write_calibration(
    model_path: str | Path,
    output_path: str | Path,
    *,
    prompt: str = DEFAULT_PROMPT,
    device: str = "auto",
    headroom: float = DEFAULT_HEADROOM,
    vocabulary_chunk: int = 2048,
) -> dict[str, Any]:
    reference = LFM2Reference(model_path, device=device)
    tokens = encode_chat_prompt(reference.model, prompt)
    start = time.monotonic()
    profile, _token = reference.calibrate(
        tokens, headroom=headroom, vocabulary_chunk=vocabulary_chunk
    )
    profile["prompt"] = {
        "utf8_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "utf8_bytes": len(prompt.encode("utf-8")),
    }
    profile["host_calibration_wall_seconds"] = time.monotonic() - start
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return profile


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM)
    parser.add_argument("--vocabulary-chunk", type=int, default=2048)
    arguments = parser.parse_args(argv)
    profile = write_calibration(
        arguments.model,
        arguments.output,
        prompt=arguments.prompt,
        device=arguments.device,
        headroom=arguments.headroom,
        vocabulary_chunk=arguments.vocabulary_chunk,
    )
    print(
        "LFM2 calibration: "
        f"tokens={len(profile['calibration_tokens'])} "
        f"activations={len(profile['activation_scales'])} "
        f"linears={len(profile['linear_input_scales'])} "
        f"next_token={profile['reference_next_token_id']} "
        f"wall_seconds={profile['host_calibration_wall_seconds']:.3f} "
        f"output={arguments.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_HEADROOM",
    "DEFAULT_PROMPT",
    "FORMAT",
    "LFM2CalibrationError",
    "LFM2Reference",
    "NativeGGUFWeights",
    "encode_chat_prompt",
    "symmetric_int8_scale",
    "write_calibration",
]
