#!/usr/bin/env python3
"""Run Qwen2.5 positions through the generated W4A8 functional CModel.

The default staged gate evaluates the prompt prefix with the affine-AWQ
Python oracle, then replaces every final-position Linear with its generated
CModel command stream.  ``--full-prompt-cmodel`` instead executes every
prompt and generated position through the Linear stream and CModel-backed
nonlinear operators while retaining the KV cache for continuous decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import types
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
for _compiler_path in (
    _ROOT / "compiler" / "traditional",
    _ROOT / "compiler" / "tvm_backend",
):
    if str(_compiler_path) not in sys.path:
        sys.path.insert(0, str(_compiler_path))

from compiler.examples.qwen3_int8.chat_python_worker import (
    generation_stop_tokens,
    load_awq_model,
)
from compiler.examples.qwen3_int8.export_deployment import rope_coefficients
from compiler.examples.qwen3_int8.host_kernels import (
    ARGMAX,
    RESIDUAL,
    RMSNORM,
    ROPE,
    SOFTMAX,
    SWIGLU,
    compile_host_template,
    rms_integer_limit,
)
from compiler.examples.qwen3_int8.run import (
    CModelRuntime,
    RelaxMatmulTemplates,
    chat_template_token_ids,
    pack_matrix_b,
)
import integer_requant


_INDEX_MAGIC = b"QWIX1\0\0\0"
_REQUEST_MAGIC = 0x31525751
_RESPONSE_MAGIC = 0x31535051
_QUANT_CPU_REFERENCE_FORMAT = "transformer_npu.qwen25_quant_cpu_first_token.v2"
_DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)


class CModelDecodeError(RuntimeError):
    """The staged Qwen2.5 CModel decode contract could not be satisfied."""


def _load_quant_cpu_reference(
    path: Path, prompt: str, tokenizer: Any, composition_sha256: str
) -> tuple[int, str, dict[str, Any]]:
    """Load and validate a reference emitted by the synchronized CPU backend."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CModelDecodeError(f"invalid quantized CPU reference: {path}") from error
    if document.get("format") != _QUANT_CPU_REFERENCE_FORMAT:
        raise CModelDecodeError("quantized CPU reference has an unsupported format")
    if document.get("backend") != "synchronized_quantized_cpu":
        raise CModelDecodeError("quantized CPU reference has the wrong backend")
    if document.get("numeric_path") != "compiler_npu_quantized_graph":
        raise CModelDecodeError("quantized CPU reference has the wrong numeric path")
    if document.get("reference_role") != "quantized_functional_oracle":
        raise CModelDecodeError("quantized CPU reference has the wrong role")
    if document.get("decode") != "greedy":
        raise CModelDecodeError("quantized CPU reference must use greedy decoding")
    if document.get("prompt") != prompt:
        raise CModelDecodeError(
            "quantized CPU reference prompt does not match the CModel prompt"
        )
    if document.get("composition_sha256") != composition_sha256:
        raise CModelDecodeError(
            "quantized CPU reference and CModel composition are from different generations"
        )
    token = document.get("token_id")
    text = document.get("token_text")
    if not isinstance(token, int) or not 0 <= token < 151936:
        raise CModelDecodeError("quantized CPU reference token ID is invalid")
    if not isinstance(text, str) or not text:
        raise CModelDecodeError("quantized CPU reference token text is invalid")
    decoded = tokenizer.decode([token], skip_special_tokens=False)
    if decoded != text:
        raise CModelDecodeError(
            "quantized CPU reference text does not match the tokenizer"
        )
    metadata = {
        "report": str(path.resolve()),
        "package": document.get("package"),
        "package_sha256": document.get("package_sha256"),
        "composition": document.get("composition"),
        "composition_sha256": document.get("composition_sha256"),
        "composition_manifest_sha256": document.get(
            "composition_manifest_sha256"
        ),
    }
    return token, text, metadata


def _semantic_validation(
    actual_token: int,
    actual_text: str,
    oracle_token: int,
    oracle_text: str,
    expected_quant_token: int | None,
    expected_quant_text: str | None,
) -> dict[str, Any]:
    """Build a text gate in addition to numeric token checks.

    The synchronized quantized CPU backend is the preferred reference when an
    expected token/text pair is supplied. The native Python result remains a
    separately reported floating-point quality oracle.
    """

    has_replacement = "\ufffd" in actual_text
    has_forbidden_control = any(
        unicodedata.category(character) == "Cc" and character not in "\t\n\r"
        for character in actual_text
    )
    decoded_text_valid = (
        bool(actual_text) and not has_replacement and not has_forbidden_control
    )
    quant_token_match = (
        None if expected_quant_token is None else actual_token == expected_quant_token
    )
    quant_text_match = (
        None if expected_quant_text is None else actual_text == expected_quant_text
    )
    reference = (
        "synchronized_quantized_cpu"
        if expected_quant_token is not None or expected_quant_text is not None
        else "python_native_oracle"
    )
    if reference == "synchronized_quantized_cpu":
        reference_match = all(
            match is not False
            for match in (quant_token_match, quant_text_match)
        )
    else:
        reference_match = actual_token == oracle_token
    return {
        "reference": reference,
        "decoded_text_nonempty": bool(actual_text),
        "decoded_text_valid_unicode": decoded_text_valid,
        "has_replacement_character": has_replacement,
        "has_forbidden_control": has_forbidden_control,
        "expected_quant_token_id": expected_quant_token,
        "expected_quant_token_text": expected_quant_text,
        "quant_token_match": quant_token_match,
        "quant_text_match": quant_text_match,
        "python_oracle_token_id": oracle_token,
        "python_oracle_token_text": oracle_text,
        "python_oracle_match": actual_token == oracle_token,
        "passed": decoded_text_valid and reference_match,
    }


class _CppMt19937_64:
    """Match libstdc++ ``std::mt19937_64`` and its [0, 1) double draw."""

    _MASK = (1 << 64) - 1
    _N = 312
    _M = 156

    def __init__(self, seed: int) -> None:
        self._state = [int(seed) & self._MASK]
        for index in range(1, self._N):
            previous = self._state[-1]
            self._state.append(
                (
                    6364136223846793005
                    * (previous ^ (previous >> 62))
                    + index
                )
                & self._MASK
            )
        self._index = self._N

    def _twist(self) -> None:
        upper_mask = 0xFFFFFFFF80000000
        lower_mask = 0x7FFFFFFF
        matrix_a = 0xB5026F5AA96619E9
        for index in range(self._N):
            mixed = (self._state[index] & upper_mask) | (
                self._state[(index + 1) % self._N] & lower_mask
            )
            value = self._state[(index + self._M) % self._N] ^ (mixed >> 1)
            if mixed & 1:
                value ^= matrix_a
            self._state[index] = value & self._MASK
        self._index = 0

    def next_u64(self) -> int:
        if self._index >= self._N:
            self._twist()
        value = self._state[self._index]
        self._index += 1
        value ^= (value >> 29) & 0x5555555555555555
        value ^= (value << 17) & 0x71D67FFFEDA60000
        value ^= (value << 37) & 0xFFF7EEE000000000
        value ^= value >> 43
        return value & self._MASK

    def random(self) -> float:
        return self.next_u64() / float(1 << 64)


def _select_official_sample(
    logits: np.ndarray,
    history: Sequence[int],
    rng: Any,
    *,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    repetition_penalty: float = 1.1,
) -> int:
    """Apply the checkpoint sampling policy to one CModel logit vector."""

    values = np.asarray(logits, dtype=np.float32).reshape(-1).copy()
    if values.size == 0 or not np.isfinite(values).all():
        raise CModelDecodeError("CModel sampling logits are empty or non-finite")
    if temperature <= 0.0 or not 0.0 < top_p <= 1.0 or top_k <= 0:
        raise CModelDecodeError("invalid CModel sampling policy")
    if repetition_penalty < 1.0:
        raise CModelDecodeError("repetition penalty must be at least one")
    if repetition_penalty != 1.0 and history:
        indices = np.fromiter(sorted(set(int(item) for item in history)), dtype=np.int64)
        scores = values[indices]
        penalty = np.float32(repetition_penalty)
        values[indices] = np.where(
            scores < 0.0,
            scores * penalty,
            scores / penalty,
        )
    values *= np.float32(1.0) / np.float32(temperature)
    count = min(top_k, values.size)
    candidates = np.argpartition(values, -count)[-count:]
    candidates = np.asarray(
        sorted((int(item) for item in candidates), key=lambda item: (-values[item], item)),
        dtype=np.int64,
    )
    selected = values[candidates]
    probabilities = np.exp(
        np.asarray(selected - selected[0], dtype=np.float64)
    )
    total = float(probabilities.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise CModelDecodeError("CModel sampling probabilities are invalid")
    probabilities /= total
    cumulative = np.cumsum(probabilities)
    keep = int(np.searchsorted(cumulative, top_p, side="left")) + 1
    keep = min(keep, count)
    kept = probabilities[:keep]
    draw = rng.random() * float(kept.sum())
    choice = int(np.searchsorted(np.cumsum(kept), draw, side="right"))
    return int(candidates[min(choice, keep - 1)])


def _logit_topk(logits: np.ndarray, count: int = 20) -> list[dict[str, float | int]]:
    values = np.asarray(logits, dtype=np.float32).reshape(-1)
    active = min(max(0, int(count)), values.size)
    if active == 0:
        return []
    candidates = np.argpartition(values, -active)[-active:]
    ordered = sorted(
        (int(item) for item in candidates), key=lambda item: (-values[item], item)
    )
    return [
        {"token_id": token, "logit": float(values[token])}
        for token in ordered
    ]


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise CModelDecodeError("CModel runner ended inside a response")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _inside(directory: Path, filename: object) -> Path:
    if not isinstance(filename, str) or not filename:
        raise CModelDecodeError("composition artifact filename is invalid")
    path = (directory / filename).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as error:
        raise CModelDecodeError("composition artifact escapes its directory") from error
    if not path.is_file():
        raise CModelDecodeError(f"composition artifact is missing: {path}")
    return path


def _build_index(document: dict[str, Any], path: Path) -> None:
    segments = document.get("segments")
    if not isinstance(segments, list) or not segments:
        raise CModelDecodeError("composition has no segments")
    payload = bytearray(
        _INDEX_MAGIC
        + struct.pack(
            "<II", len(segments), int(document["l1_layout"]["activation"]["base"])
        )
    )
    for segment in segments:
        command = segment["command_image"]
        weight = segment["weight_image"]
        parameter = segment["parameter_image"]
        first, stop = segment["columns"]
        payload.extend(
            struct.pack(
                "<QIQIQIIII",
                int(command["offset"]),
                int(command["size_bytes"]),
                int(weight["offset"]),
                int(weight["size_bytes"]),
                int(parameter["offset"]),
                int(parameter["size_bytes"]),
                int(first),
                int(stop),
                int(document["l1_layout"]["output_tile"]["base"]),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class CModelStream:
    """Own one persistent CModel process and aggregate segment counters."""

    def __init__(
        self,
        runner: Path,
        directory: Path,
        document: dict[str, Any],
        index_path: Path,
        ddr_read_latency: int,
    ) -> None:
        _build_index(document, index_path)
        artifacts = document["artifacts"]
        commands = _inside(directory, artifacts["commands"]["file"])
        weights = _inside(directory, artifacts["weights"]["file"])
        parameters = _inside(directory, artifacts["parameters"]["file"])
        self.process = subprocess.Popen(
            [
                str(runner), str(commands), str(weights), str(parameters),
                str(index_path), str(ddr_read_latency),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise CModelDecodeError("cannot create CModel runner pipes")
        self.cycles = 0
        self.core_active_cycles = 0
        self.dma_active_cycles = 0
        self.matrix_mac_active_cycles = 0
        self.command_count = 0
        self.segment_count = 0
        self.dma_ledger = {
            "stream_read_bytes": 0,
            "stream_read_transactions": 0,
            "stream_read_cycles": 0,
            "scalar_read_bytes": 0,
            "scalar_read_cycles": 0,
            "scalar_write_bytes": 0,
            "scalar_write_cycles": 0,
            "l1_source_cycles": 0,
            "l1_destination_cycles": 0,
            "element_cycles": 0,
            "fixed_cycles": 0,
        }

    def execute(
        self,
        segment_index: int,
        activation: np.ndarray,
        output_elements: int,
        output_dtype: str,
    ) -> np.ndarray:
        activation_i8 = np.ascontiguousarray(activation, dtype=np.int8).reshape(-1)
        numpy_dtype = {"int8": np.int8, "int16": np.int16}.get(output_dtype)
        if numpy_dtype is None:
            raise CModelDecodeError(
                f"CModel stream does not support {output_dtype} Linear output"
            )
        output_bytes = output_elements * np.dtype(numpy_dtype).itemsize
        request = struct.pack(
            "<IIII", _REQUEST_MAGIC, segment_index, activation_i8.nbytes, output_bytes
        )
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(request)
        self.process.stdin.write(activation_i8.tobytes())
        self.process.stdin.flush()
        response = _read_exact(self.process.stdout, 136)
        values = struct.unpack("<IIII15Q", response)
        magic, status, output_bytes, commands = values[:4]
        cycles, core, dma, matrix = values[4:8]
        if magic != _RESPONSE_MAGIC:
            raise CModelDecodeError("CModel runner returned an invalid response magic")
        if status != 0 or output_bytes != output_elements * np.dtype(numpy_dtype).itemsize:
            raise CModelDecodeError(
                f"CModel segment {segment_index} failed: status={status}, "
                f"output_bytes={output_bytes}, expected_elements={output_elements}"
            )
        result = np.frombuffer(
            _read_exact(self.process.stdout, output_bytes), dtype=numpy_dtype
        ).copy()
        self.cycles += cycles
        self.core_active_cycles += core
        self.dma_active_cycles += dma
        self.matrix_mac_active_cycles += matrix
        self.command_count += commands
        self.segment_count += 1
        for key, value in zip(self.dma_ledger, values[8:], strict=True):
            self.dma_ledger[key] += value
        return result

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        return_code = self.process.wait()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace") \
            if self.process.stderr is not None else ""
        if return_code != 0:
            raise CModelDecodeError(
                f"CModel runner exited with {return_code}: {stderr.strip()}"
            )


class LinearCModelSubstitution:
    """Temporarily route every composed decoder Linear through CModel."""

    def __init__(
        self,
        model: Any,
        torch_module: Any,
        stream: CModelStream,
        document: dict[str, Any],
    ) -> None:
        self.model = model
        self.torch = torch_module
        self.stream = stream
        self.document = document
        self.originals: dict[str, Any] = {}
        self.executed: list[str] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.activations: dict[int, np.ndarray] = {}
        segments_by_linear: dict[int, list[int]] = defaultdict(list)
        for segment_index, segment in enumerate(document["segments"]):
            segments_by_linear[int(segment["linear_index"])].append(segment_index)
        self.segments_by_linear = dict(segments_by_linear)

    def begin_token(self) -> None:
        """Start one decode position while retaining aggregate diagnostics."""

        self.activations.clear()

    def _forward(self, linear_index: int, name: str, values: Any) -> Any:
        plan = self.document["linears"][linear_index]
        if values.numel() != int(plan["k"]):
            raise CModelDecodeError(
                f"{name} received {values.numel()} elements; staged CModel requires M=1, K={plan['k']}"
            )
        scale = float(plan["activation_scale"])
        activation = np.clip(
            np.rint(values.detach().float().cpu().numpy().reshape(-1) / scale),
            -127,
            127,
        ).astype(np.int8)
        if linear_index in self.activations:
            raise CModelDecodeError(f"{name} executed more than once at the decode position")
        self.activations[linear_index] = activation.copy()
        input_saturation = float(np.mean(np.abs(activation.astype(np.int16)) == 127))
        output_dtype = str(plan.get("output_dtype", "int8"))
        numpy_dtype = {"int8": np.int8, "int16": np.int16}.get(output_dtype)
        if numpy_dtype is None:
            raise CModelDecodeError(f"{name} has unsupported output dtype {output_dtype}")
        quantized = np.empty(int(plan["n"]), dtype=numpy_dtype)
        for segment_index in self.segments_by_linear[linear_index]:
            segment = self.document["segments"][segment_index]
            first, stop = (int(item) for item in segment["columns"])
            quantized[first:stop] = self.stream.execute(
                segment_index, activation, stop - first, output_dtype
            )
        output = quantized.astype(np.float32) * float(plan["output_scale"])
        with self.torch.inference_mode():
            reference_tensor = self.originals[name](values)
        reference = reference_tensor.detach().float().cpu().numpy().reshape(-1)
        difference = output.astype(np.float64) - reference.astype(np.float64)
        denominator = float(
            np.linalg.norm(output.astype(np.float64))
            * np.linalg.norm(reference.astype(np.float64))
        )
        cosine = float(np.dot(output, reference) / denominator) if denominator else 1.0
        reference_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
        rmse = float(np.sqrt(np.mean(difference**2)))
        self.diagnostics.append(
            {
                "cosine": cosine,
                "input_saturation_fraction": input_saturation,
                "name": name,
                "normalized_rmse": rmse / max(reference_rms, 1.0e-12),
                "saturation_fraction": float(np.mean(np.abs(quantized.astype(np.int16)) == 127)),
            }
        )
        self.executed.append(name)
        return self.torch.from_numpy(output).to(
            device=values.device, dtype=values.dtype
        ).reshape(*values.shape[:-1], int(plan["n"]))

    def __enter__(self) -> LinearCModelSubstitution:
        modules = dict(self.model.named_modules())
        for linear_index, plan in enumerate(self.document["linears"]):
            name = str(plan["name"])
            module = modules.get(name)
            if module is None:
                raise CModelDecodeError(f"model has no composed Linear {name}")
            self.originals[name] = module.forward

            def forward(bound_module: Any, values: Any, *, _index: int = linear_index,
                        _name: str = name) -> Any:
                del bound_module
                return self._forward(_index, _name, values)

            module.forward = types.MethodType(forward, module)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        modules = dict(self.model.named_modules())
        for name, forward in self.originals.items():
            modules[name].forward = forward

    def write_activation_bundle(
        self, manifest_path: Path, *, expected_token: int
    ) -> None:
        image_path = manifest_path.with_suffix(".bin")
        payload = bytearray()
        records: list[dict[str, Any]] = []
        for linear_index, plan in enumerate(self.document["linears"]):
            activation = self.activations.get(linear_index)
            if activation is None:
                raise CModelDecodeError(
                    f"cannot export activation bundle: missing {plan['name']}"
                )
            payload.extend(bytes((-len(payload)) % 64))
            offset = len(payload)
            encoded = activation.tobytes()
            payload.extend(encoded)
            records.append(
                {
                    "bytes": len(encoded),
                    "linear_index": linear_index,
                    "name": plan["name"],
                    "offset": offset,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
            )
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(payload)
        manifest = {
            "activation_image": image_path.name,
            "activation_image_bytes": len(payload),
            "activation_image_sha256": hashlib.sha256(payload).hexdigest(),
            "composition_sha256": self.document["composition_sha256"],
            "expected_token_id": expected_token,
            "format": "transformer_npu.qwen25_awq_decode_activations.v1",
            "linears": records,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


class FullCModelOperators:
    """Execute the non-Linear Qwen decode operators through NPU CModel.

    Tensor conversion remains in this validation process so each hardware
    operator can be compared with the official AWQ graph.  The deployable
    static program uses the same compiler templates without these Host
    round-trips.
    """

    def __init__(self, *, epsilon: float, head_dim: int, rope_theta: float) -> None:
        self.runtime = CModelRuntime()
        self.epsilon = float(epsilon)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.matmul_templates = RelaxMatmulTemplates(dtype="int8")
        self.templates: dict[tuple[int, int], Any] = {}
        self.diagnostics: list[dict[str, Any]] = []
        self.invocations: dict[str, int] = defaultdict(int)
        self.total_counters = {
            name: 0 for name in self.runtime.counters()
        }
        self.counters_by_kind: dict[str, dict[str, int]] = {}

    def close(self) -> None:
        self.runtime.close()

    @staticmethod
    def _quantize(values: np.ndarray, limit: int = 32767) -> tuple[np.ndarray, float]:
        source = np.asarray(values, dtype=np.float32)
        maximum = float(np.max(np.abs(source))) if source.size else 0.0
        scale = 1.0 if maximum == 0.0 else max(1.0e-30, maximum / float(limit))
        encoded = np.clip(np.rint(source / scale), -limit, limit).astype(np.int16)
        return encoded, scale

    @staticmethod
    def _patch_constants(template: Any, records: Sequence[Sequence[int]]) -> bytes:
        image = bytearray(template.result.constant_image)
        if len(records) != len(template.parameter_segments):
            raise CModelDecodeError("Complex parameter record count mismatch")
        for (offset, size), words in zip(
            template.parameter_segments, records, strict=True
        ):
            encoded = struct.pack("<16i", *(int(value) for value in words))
            if size != len(encoded) or offset + size > len(image):
                raise CModelDecodeError("Complex parameter record is outside constants")
            image[offset : offset + size] = encoded
        return bytes(image)

    def _template(self, kind: int, width: int) -> Any:
        key = (kind, width)
        if key not in self.templates:
            self.templates[key] = compile_host_template(
                kind, width, epsilon=self.epsilon
            )
        return self.templates[key]

    def _invoke(
        self,
        kind: int,
        width: int,
        inputs: Sequence[np.ndarray],
        records: Sequence[Sequence[int]] = (),
    ) -> np.ndarray:
        template = self._template(kind, width)
        constants = self._patch_constants(template, records)
        result = self.runtime.invoke_many(template.result, constants, inputs)[0]
        self._accumulate_counters(str(kind))
        self.invocations[str(kind)] += 1
        return result

    def _accumulate_counters(self, kind: str) -> None:
        """Accumulate one Runtime invocation before its next soft reset.

        npu_tvm_runtime_invoke() resets the device at the beginning of every
        invocation.  The platform counters therefore describe the most recent
        invocation rather than the lifetime of this Python object.
        """
        current = self.runtime.counters()
        kind_counters = self.counters_by_kind.setdefault(
            kind, {name: 0 for name in current}
        )
        for name, value in current.items():
            self.total_counters[name] += int(value)
            kind_counters[name] += int(value)

    def _record_error(self, name: str, actual: np.ndarray, reference: np.ndarray) -> None:
        left = np.asarray(actual, dtype=np.float64).reshape(-1)
        right = np.asarray(reference, dtype=np.float64).reshape(-1)
        difference = left - right
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        self.diagnostics.append(
            {
                "name": name,
                "cosine": float(np.dot(left, right) / denominator)
                if denominator
                else 1.0,
                "max_abs_error": float(np.max(np.abs(difference))),
                "normalized_rmse": float(np.sqrt(np.mean(difference * difference)))
                / max(float(np.sqrt(np.mean(right * right))), 1.0e-12),
            }
        )

    def rms_norm(self, name: str, values: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        source = np.asarray(values, dtype=np.float32).reshape(-1)
        weight = np.asarray(gamma, dtype=np.float32).reshape(-1)
        width = source.size
        x, x_scale = self._quantize(source, rms_integer_limit(width))
        g, g_scale = self._quantize(weight)
        output_scale = max(1.0e-30, g_scale * np.sqrt(float(width)))
        params = integer_requant.prepare_qnorm_parameters(
            x_scale, 0, g_scale, 0, output_scale, 0, "int16",
            epsilon=self.epsilon,
        ).words()
        encoded = self._invoke(
            RMSNORM, width, [x.reshape(1, width), g], [params]
        )
        actual = encoded.reshape(-1).astype(np.float32) * np.float32(output_scale)
        variance = np.mean(source * source, dtype=np.float32)
        reference = source * np.float32(1.0 / np.sqrt(variance + self.epsilon)) * weight
        self._record_error(name, actual, reference)
        return actual

    def rope(self, name: str, values: np.ndarray, position: int) -> np.ndarray:
        source = np.asarray(values, dtype=np.float32)
        flat = source.reshape(-1, self.head_dim)
        coefficients = rope_coefficients(
            position + 1, self.head_dim, self.rope_theta
        )[position]
        output = np.empty_like(flat)
        for head, row in enumerate(flat):
            encoded, scale = self._quantize(row, 23169)
            result = self._invoke(
                ROPE,
                self.head_dim,
                [
                    encoded.reshape(1, self.head_dim),
                    coefficients.reshape(1, self.head_dim),
                ],
            )
            output[head] = result.reshape(-1).astype(np.float32) * np.float32(scale)
        half = self.head_dim // 2
        coefficient_f32 = coefficients.astype(np.float32) / np.float32(32768.0)
        reference = np.empty_like(flat)
        reference[:, :half] = (
            flat[:, :half] * coefficient_f32[:half]
            - flat[:, half:] * coefficient_f32[half:]
        )
        reference[:, half:] = (
            flat[:, half:] * coefficient_f32[:half]
            + flat[:, :half] * coefficient_f32[half:]
        )
        self._record_error(name, output, reference)
        return output.reshape(source.shape)

    def matmul(self, name: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        a = np.asarray(left, dtype=np.float32)
        b = np.asarray(right, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise CModelDecodeError(f"{name} has invalid Matrix dimensions")
        qa16, a_scale = self._quantize(a, 127)
        qb16, b_scale = self._quantize(b, 127)
        qa = qa16.astype(np.int8)
        qb = qb16.astype(np.int8)
        template = self.matmul_templates.get(a.shape[0], a.shape[1], b.shape[1])
        constants = template.constant_image(pack_matrix_b(qb, dtype="int8"))
        accumulator = self.runtime.invoke(template, constants, qa)
        self._accumulate_counters("matrix")
        self.invocations["matrix"] += 1
        actual = accumulator.astype(np.float32) * np.float32(a_scale * b_scale)
        self._record_error(name, actual, a @ b)
        return actual

    def matmul_rows_shared_right(
        self, name: str, left: np.ndarray, right: np.ndarray
    ) -> np.ndarray:
        """Run several independent rows while loading the shared B matrix once.

        GQA heads that select the same KV head share an identical key/value
        matrix.  Quantizing A per row preserves the former per-head numeric
        contract, while one Direct Matrix invocation avoids loading B once
        for every query head.
        """
        a = np.asarray(left, dtype=np.float32)
        b = np.asarray(right, dtype=np.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise CModelDecodeError(f"{name} has invalid grouped Matrix dimensions")
        qa = np.empty(a.shape, dtype=np.int8)
        row_scales = np.empty((a.shape[0], 1), dtype=np.float32)
        for row in range(a.shape[0]):
            encoded, scale = self._quantize(a[row], 127)
            qa[row] = encoded.astype(np.int8)
            row_scales[row, 0] = np.float32(scale)
        qb16, b_scale = self._quantize(b, 127)
        qb = qb16.astype(np.int8)
        template = self.matmul_templates.get(a.shape[0], a.shape[1], b.shape[1])
        constants = template.constant_image(pack_matrix_b(qb, dtype="int8"))
        accumulator = self.runtime.invoke(template, constants, qa)
        self._accumulate_counters("matrix")
        self.invocations["matrix"] += 1
        actual = accumulator.astype(np.float32) * (
            row_scales * np.float32(b_scale)
        )
        self._record_error(name, actual, a @ b)
        return actual

    def softmax(self, name: str, values: np.ndarray) -> np.ndarray:
        source = np.asarray(values, dtype=np.float32).reshape(-1)
        bucket = next(
            candidate
            for candidate in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
            if candidate >= source.size
        )
        shifted = source - np.max(source)
        maximum = float(np.max(np.abs(shifted))) if shifted.size else 0.0
        input_scale = 1.0 / 256.0 if maximum == 0.0 else max(
            1.0e-30, maximum / 32767.0
        )
        encoded = np.full((1, bucket), -32768, dtype=np.int16)
        encoded[0, : source.size] = np.clip(
            np.rint(shifted / input_scale), -32767, 0
        ).astype(np.int16)
        template = self._template(SOFTMAX, bucket)
        constants = bytearray(template.result.constant_image)
        params = integer_requant.prepare_qsoftmax_parameters(
            input_scale, 0, 1.0 / 32767.0, 0, "int16"
        ).words()
        constants[:64] = struct.pack("<16i", *(int(value) for value in params))
        result = self.runtime.invoke_many(
            template.result, bytes(constants), [encoded]
        )[0].reshape(-1)
        self._accumulate_counters(str(SOFTMAX))
        self.invocations[str(SOFTMAX)] += 1
        actual = result[: source.size].astype(np.float32) / np.float32(32767.0)
        reference = np.exp(shifted).astype(np.float32)
        reference /= np.sum(reference, dtype=np.float32)
        self._record_error(name, actual, reference)
        return actual

    def residual(self, name: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        x, x_scale = self._quantize(left)
        y, y_scale = self._quantize(right)
        if not np.any(x) and np.any(y):
            x_scale = y_scale
        if not np.any(y) and np.any(x):
            y_scale = x_scale
        output_scale = x_scale + y_scale
        params = integer_requant.prepare_qadd_parameters(
            x_scale, 0, y_scale, 0, output_scale, 0, "int16"
        ).words()
        width = x.size
        result = self._invoke(
            RESIDUAL,
            width,
            [x.reshape(1, width), y.reshape(1, width)],
            [params],
        )
        actual = result.reshape(-1).astype(np.float32) * np.float32(output_scale)
        self._record_error(name, actual, np.asarray(left) + np.asarray(right))
        return actual

    def swiglu(self, name: str, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        x, x_scale = self._quantize(gate)
        y, y_scale = self._quantize(up)
        output_scale = max(1.0e-30, x_scale * y_scale * 32767.0)
        activation = integer_requant.prepare_qactivation_parameters(
            x_scale, 0, x_scale, 0, "int16", clip_min=-80.0, clip_max=80.0
        ).words()
        multiply = integer_requant.prepare_qmul_parameters(
            x_scale, 0, y_scale, 0, output_scale, 0, "int16"
        ).words()
        width = x.size
        result = self._invoke(
            SWIGLU,
            width,
            [x.reshape(1, width), y.reshape(1, width)],
            [activation, multiply],
        )
        actual = result.reshape(-1).astype(np.float32) * np.float32(output_scale)
        gate_f32 = np.asarray(gate, dtype=np.float32)
        reference = gate_f32 / (1.0 + np.exp(-np.clip(gate_f32, -80.0, 80.0)))
        reference *= np.asarray(up, dtype=np.float32)
        self._record_error(name, actual, reference)
        return actual

    def argmax(self, logits: np.ndarray) -> int:
        values = np.ascontiguousarray(logits, dtype=np.float32).reshape(1, -1)
        result = self._invoke(ARGMAX, values.size, [values.view(np.int32)])
        return int(result.item())

    def counters(self) -> dict[str, int]:
        return dict(self.total_counters)


def _full_cmodel_decode(
    model: Any,
    torch_module: Any,
    input_id: Any,
    prefix_cache: Any,
    position: int,
    substitution: LinearCModelSubstitution,
    operators: FullCModelOperators,
) -> tuple[int, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Run one Qwen2 decode position with every numerical operator on CModel."""

    with torch_module.inference_mode():
        hidden = model.model.embed_tokens(input_id).detach().float().cpu().numpy().reshape(-1)
    head_count = int(model.config.num_attention_heads)
    kv_head_count = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size) // head_count
    repeats = head_count // kv_head_count
    updated_cache: list[tuple[np.ndarray, np.ndarray]] = []

    def linear(module: Any, values: np.ndarray) -> np.ndarray:
        tensor = torch_module.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(
            device=input_id.device, dtype=module.weight.dtype
        ).reshape(1, 1, -1)
        with torch_module.inference_mode():
            return module(tensor).detach().float().cpu().numpy().reshape(-1)

    for layer_index, layer in enumerate(model.model.layers):
        residual0 = hidden
        gamma0 = layer.input_layernorm.weight.detach().float().cpu().numpy()
        normalized = operators.rms_norm(
            f"layer{layer_index}.input_norm", hidden, gamma0
        )
        query = linear(layer.self_attn.q_proj, normalized).reshape(head_count, head_dim)
        key = linear(layer.self_attn.k_proj, normalized).reshape(kv_head_count, head_dim)
        value = linear(layer.self_attn.v_proj, normalized).reshape(kv_head_count, head_dim)
        query = operators.rope(f"layer{layer_index}.query_rope", query, position)
        key = operators.rope(f"layer{layer_index}.key_rope", key, position)
        if hasattr(prefix_cache, "layers"):
            prefix_layer = prefix_cache.layers[layer_index]
            prefix_key = prefix_layer.keys.detach().float().cpu().numpy()[0]
            prefix_value = prefix_layer.values.detach().float().cpu().numpy()[0]
        else:
            prefix_key, prefix_value = prefix_cache[layer_index]
        keys = np.concatenate((prefix_key, key[:, None, :]), axis=1)
        values = np.concatenate((prefix_value, value[:, None, :]), axis=1)
        updated_cache.append((keys, values))
        context = np.empty((head_count, head_dim), dtype=np.float32)
        for kv_head in range(kv_head_count):
            head_start = kv_head * repeats
            head_stop = head_start + repeats
            scores = operators.matmul_rows_shared_right(
                f"layer{layer_index}.qk.kv{kv_head}",
                query[head_start:head_stop],
                keys[kv_head].T,
            ) * np.float32(head_dim ** -0.5)
            probability = np.empty_like(scores)
            for local_head in range(repeats):
                head = head_start + local_head
                probability[local_head] = operators.softmax(
                    f"layer{layer_index}.softmax.h{head}",
                    scores[local_head],
                )
            context[head_start:head_stop] = operators.matmul_rows_shared_right(
                f"layer{layer_index}.pv.kv{kv_head}",
                probability,
                values[kv_head],
            )
        attention = linear(layer.self_attn.o_proj, context.reshape(-1))
        hidden = operators.residual(
            f"layer{layer_index}.residual0", residual0, attention
        )
        residual1 = hidden
        gamma1 = layer.post_attention_layernorm.weight.detach().float().cpu().numpy()
        normalized = operators.rms_norm(
            f"layer{layer_index}.post_norm", hidden, gamma1
        )
        gate = linear(layer.mlp.gate_proj, normalized)
        up = linear(layer.mlp.up_proj, normalized)
        activated = operators.swiglu(f"layer{layer_index}.swiglu", gate, up)
        down = linear(layer.mlp.down_proj, activated)
        hidden = operators.residual(
            f"layer{layer_index}.residual1", residual1, down
        )

    final_gamma = model.model.norm.weight.detach().float().cpu().numpy()
    hidden = operators.rms_norm("final_norm", hidden, final_gamma)
    logits = linear(model.lm_head, hidden)
    return operators.argmax(logits), logits, updated_cache


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=_ROOT / ".work/models/qwen25_awq")
    parser.add_argument("--tokenizer", type=Path, default=_ROOT / ".work/models/qwen25_tokenizer")
    parser.add_argument(
        "--composition", type=Path,
        default=_ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v1",
    )
    parser.add_argument(
        "--runner", type=Path,
        default=_ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_stream_cmodel_runner",
    )
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--system-prompt", default=_DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help="generate this many response tokens; values above one require full prompt CModel",
    )
    parser.add_argument(
        "--official-sampling",
        action="store_true",
        help=(
            "sample with temperature=0.7, top-p=0.8, top-k=20, repetition "
            "penalty=1.1 and seed 42 instead of diagnostic greedy argmax"
        ),
    )
    parser.add_argument(
        "--expected-quant-report",
        type=Path,
        help=(
            "JSON first-token reference generated by the synchronized "
            "quantized CPU backend"
        ),
    )
    parser.add_argument(
        "--expected-quant-token-id",
        type=int,
        help="token ID produced by the synchronized quantized CPU reference",
    )
    parser.add_argument(
        "--expected-quant-token-text",
        help="decoded token text produced by the synchronized quantized CPU reference",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cmodel-ddr-read-latency",
        type=int,
        default=6,
        help=(
            "first-beat latency used by the CModel DDR stream ledger; six "
            "cycles matches a row hit in the timed SoC DDR model"
        ),
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=40_000_000,
        help="fail when the staged CModel token exceeds this cycle budget",
    )
    parser.add_argument(
        "--verbose-diagnostics",
        action="store_true",
        help="include per-Linear quantization diagnostics in the JSON report",
    )
    parser.add_argument(
        "--activation-bundle",
        type=Path,
        help="write final-position INT8 Linear inputs for staged SoC validation",
    )
    parser.add_argument(
        "--full-cmodel-operators",
        action="store_true",
        help=(
            "execute RMSNorm, RoPE, QK/PV Matrix, Softmax, SwiGLU, "
            "residual and Argmax through CModel as well as every Linear"
        ),
    )
    parser.add_argument(
        "--full-prompt-cmodel",
        action="store_true",
        help=(
            "build the complete prompt KV cache token by token through the "
            "full CModel operator path before validating the first output token"
        ),
    )
    args = parser.parse_args(argv)
    if args.full_prompt_cmodel:
        args.full_cmodel_operators = True
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.max_new_tokens > 1 and not args.full_prompt_cmodel:
        parser.error("multi-token generation requires --full-prompt-cmodel")
    if args.official_sampling and args.expected_quant_report is not None:
        parser.error("official sampling cannot use a greedy first-token report")
    if args.max_cycles <= 0:
        parser.error("--max-cycles must be positive")
    if not 1 <= args.cmodel_ddr_read_latency <= 65535:
        parser.error("--cmodel-ddr-read-latency must be in 1..65535")
    if args.expected_quant_token_id is not None and not (
        0 <= args.expected_quant_token_id < 151936
    ):
        parser.error("--expected-quant-token-id must be in 0..151935")
    if args.expected_quant_token_text == "":
        parser.error("--expected-quant-token-text must not be empty")
    if args.expected_quant_report is not None and (
        args.expected_quant_token_id is not None
        or args.expected_quant_token_text is not None
    ):
        parser.error(
            "--expected-quant-report cannot be combined with explicit quant token fields"
        )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoTokenizer

    if not args.runner.is_file():
        raise CModelDecodeError(f"CModel stream runner is missing: {args.runner}")
    composition_path = args.composition / "composition.json"
    document = json.loads(composition_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    expected_quant_token = args.expected_quant_token_id
    expected_quant_text = args.expected_quant_token_text
    quant_reference_metadata: dict[str, Any] | None = None
    if args.expected_quant_report is not None:
        (
            expected_quant_token,
            expected_quant_text,
            quant_reference_metadata,
        ) = _load_quant_cpu_reference(
            args.expected_quant_report,
            args.prompt,
            tokenizer,
            str(document.get("composition_sha256", "")),
        )
    messages = [
        {"role": "system", "content": args.system_prompt},
        {"role": "user", "content": args.prompt},
    ]
    prompt_ids = chat_template_token_ids(tokenizer, messages, enable_thinking=False)
    if len(prompt_ids) < 2:
        raise CModelDecodeError("chat prompt must contain at least two tokens")
    device = torch.device(args.device)
    model = load_awq_model(args.model, torch, device)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        oracle = model(input_ids=input_ids, use_cache=False, return_dict=True)
        oracle_token = int(torch.argmax(oracle.logits[0, -1]).item())
        prefix = model(input_ids=input_ids[:, :-1], use_cache=True, return_dict=True)
    del oracle
    torch.cuda.empty_cache()

    index_path = args.composition / "segments.qwix.bin"
    stream = CModelStream(
        args.runner.resolve(), args.composition.resolve(), document, index_path,
        args.cmodel_ddr_read_latency,
    )
    started = time.monotonic()
    substitution = LinearCModelSubstitution(model, torch, stream, document)
    operators: FullCModelOperators | None = None
    operator_counters: dict[str, int] | None = None
    generated_tokens: list[int] = []
    generated_text = ""
    prefill_cycles = 0
    prefill_stream_cycles = 0
    terminated_by_stop = False
    first_sampling_topk: list[dict[str, float | int]] = []
    try:
        with substitution:
            if args.full_cmodel_operators:
                head_dim = int(
                    getattr(
                        model.config,
                        "head_dim",
                        int(model.config.hidden_size)
                        // int(model.config.num_attention_heads),
                    )
                )
                rope_parameters = getattr(model.config, "rope_parameters", {})
                rope_theta = float(
                    getattr(
                        model.config,
                        "rope_theta",
                        rope_parameters.get("rope_theta", 10000.0),
                    )
                )
                operators = FullCModelOperators(
                    epsilon=float(model.config.rms_norm_eps),
                    head_dim=head_dim,
                    rope_theta=rope_theta,
                )
                if args.full_prompt_cmodel:
                    empty = np.empty((int(model.config.num_key_value_heads), 0,
                                      head_dim), dtype=np.float32)
                    cmodel_cache: Any = [
                        (empty.copy(), empty.copy())
                        for _ in range(int(model.config.num_hidden_layers))
                    ]
                    actual_token = -1
                    last_logits: np.ndarray | None = None
                    for position, token_id in enumerate(prompt_ids):
                        substitution.begin_token()
                        token_tensor = torch.tensor(
                            [[token_id]], dtype=torch.long, device=device
                        )
                        actual_token, last_logits, cmodel_cache = _full_cmodel_decode(
                            model,
                            torch,
                            token_tensor,
                            cmodel_cache,
                            position,
                            substitution,
                            operators,
                        )
                        print(
                            "QWEN25_FULL_CMODEL_PREFILL "
                            f"position={position + 1}/{len(prompt_ids)} "
                            f"candidate={actual_token} cycles={stream.cycles}",
                            file=sys.stderr,
                            flush=True,
                        )
                    prefill_stream_cycles = stream.cycles
                    prefill_cycles = stream.cycles + operators.counters()["cycles"]
                    if last_logits is None:
                        raise CModelDecodeError("full prompt produced no logits")
                    stop_tokens = set(generation_stop_tokens(args.model, tokenizer))
                    history = list(prompt_ids)
                    rng = _CppMt19937_64(42)
                    for generated_index in range(args.max_new_tokens):
                        if generated_index == 0:
                            first_sampling_topk = _logit_topk(last_logits)
                            print(
                                "QWEN25_FULL_CMODEL_SAMPLING_TOPK "
                                + json.dumps(first_sampling_topk, ensure_ascii=False),
                                file=sys.stderr,
                                flush=True,
                            )
                        if args.official_sampling:
                            next_token = _select_official_sample(
                                last_logits, history, rng
                            )
                        else:
                            next_token = int(actual_token)
                        generated_tokens.append(next_token)
                        history.append(next_token)
                        piece = tokenizer.decode(
                            [next_token], skip_special_tokens=False
                        )
                        print(
                            "QWEN25_FULL_CMODEL_TOKEN "
                            f"index={generated_index} token_id={next_token} "
                            f"text={json.dumps(piece, ensure_ascii=False)}",
                            file=sys.stderr,
                            flush=True,
                        )
                        if next_token in stop_tokens:
                            terminated_by_stop = True
                            break
                        if generated_index + 1 == args.max_new_tokens:
                            break
                        substitution.begin_token()
                        token_tensor = torch.tensor(
                            [[next_token]], dtype=torch.long, device=device
                        )
                        actual_token, last_logits, cmodel_cache = _full_cmodel_decode(
                            model,
                            torch,
                            token_tensor,
                            cmodel_cache,
                            len(prompt_ids) + generated_index,
                            substitution,
                            operators,
                        )
                    actual_token = generated_tokens[0]
                    generated_text = tokenizer.decode(
                        generated_tokens, skip_special_tokens=True
                    )
                else:
                    substitution.begin_token()
                    actual_token, _, _ = _full_cmodel_decode(
                        model,
                        torch,
                        input_ids[:, -1:],
                        prefix.past_key_values,
                        len(prompt_ids) - 1,
                        substitution,
                        operators,
                    )
            else:
                with torch.inference_mode():
                    result = model(
                        input_ids=input_ids[:, -1:],
                        past_key_values=prefix.past_key_values,
                        use_cache=False,
                        return_dict=True,
                    )
                actual_token = int(torch.argmax(result.logits[0, -1]).item())
                generated_tokens = [actual_token]
                generated_text = tokenizer.decode(
                    generated_tokens, skip_special_tokens=True
                )
    finally:
        if operators is not None:
            operator_counters = operators.counters()
            operators.close()
        stream.close()
    if not generated_tokens:
        generated_tokens = [actual_token]
        generated_text = tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        )
    wall_seconds = time.monotonic() - started
    expected_linears = len(document["linears"]) * (
        (len(prompt_ids) + max(0, len(generated_tokens) - 1))
        if args.full_prompt_cmodel else 1
    )
    if len(substitution.executed) != expected_linears:
        raise CModelDecodeError(
            f"executed {len(substitution.executed)} Linears, expected {expected_linears}"
        )
    if args.activation_bundle is not None:
        substitution.write_activation_bundle(
            args.activation_bundle, expected_token=oracle_token
        )
    full_cmodel_cycles = stream.cycles + (
        0 if operator_counters is None else operator_counters["cycles"]
    )
    decode_cmodel_cycles = max(0, full_cmodel_cycles - prefill_cycles)
    if args.full_prompt_cmodel and len(generated_tokens) > 1:
        budget_cycles = decode_cmodel_cycles // (len(generated_tokens) - 1)
    else:
        budget_cycles = (
            full_cmodel_cycles if args.full_cmodel_operators else stream.cycles
        )
    actual_token_text = tokenizer.decode([actual_token], skip_special_tokens=False)
    oracle_token_text = tokenizer.decode([oracle_token], skip_special_tokens=False)
    semantic_validation = _semantic_validation(
        actual_token,
        actual_token_text,
        oracle_token,
        oracle_token_text,
        expected_quant_token,
        expected_quant_text,
    )
    if args.official_sampling:
        full_text_has_replacement = "\ufffd" in generated_text
        full_text_has_forbidden_control = any(
            unicodedata.category(character) == "Cc"
            and character not in "\t\n\r"
            for character in generated_text
        )
        full_text_valid = (
            bool(generated_text.strip())
            and not full_text_has_replacement
            and not full_text_has_forbidden_control
        )
        semantic_validation["reference"] = "official_sampling_full_text_review"
        semantic_validation["python_oracle_match"] = None
        semantic_validation["full_text_nonempty"] = bool(generated_text.strip())
        semantic_validation["full_text_valid_unicode"] = full_text_valid
        semantic_validation["full_text_has_replacement_character"] = (
            full_text_has_replacement
        )
        semantic_validation["full_text_has_forbidden_control"] = (
            full_text_has_forbidden_control
        )
        semantic_validation["structural_passed"] = full_text_valid
        semantic_validation["passed"] = False
        semantic_validation["semantic_review_status"] = "pending"
        semantic_validation["requires_full_text_semantic_review"] = True
    if quant_reference_metadata is not None:
        semantic_validation["quant_cpu_reference"] = quant_reference_metadata
    report = {
        "actual_token_id": actual_token,
        "actual_token_text": actual_token_text,
        "cmodel_commands": stream.command_count,
        "cmodel_core_active_cycles": stream.core_active_cycles,
        "cmodel_cycles": stream.cycles,
        "cmodel_dma_active_cycles": stream.dma_active_cycles,
        "cmodel_dma_ledger": stream.dma_ledger,
        "cmodel_matrix_mac_active_cycles": stream.matrix_mac_active_cycles,
        "cmodel_ddr_read_latency": args.cmodel_ddr_read_latency,
        "cmodel_segments": stream.segment_count,
        "executed_linears": len(substitution.executed),
        "lm_head_on_cmodel": any(
            plan.get("name") == "lm_head" for plan in document["linears"]
        ),
        "oracle_token_id": oracle_token,
        "oracle_token_text": oracle_token_text,
        "prompt": args.prompt,
        "prompt_tokens": len(prompt_ids),
        "full_cmodel_operators": args.full_cmodel_operators,
        "full_prompt_cmodel": args.full_prompt_cmodel,
        "decode_policy": (
            "official_sampling" if args.official_sampling else "greedy_argmax"
        ),
        "generated_token_ids": generated_tokens,
        "generated_text": generated_text,
        "generated_tokens": len(generated_tokens),
        "termination_reason": (
            "stop_token" if terminated_by_stop else "max_new_tokens"
        ),
        "first_sampling_topk": first_sampling_topk,
        "prefill_cmodel_cycles": prefill_cycles,
        "prefill_stream_cycles": prefill_stream_cycles,
        "decode_cmodel_cycles": decode_cmodel_cycles,
        "decode_simulated_token_s_at_100mhz": (
            0.0
            if len(generated_tokens) <= 1 or decode_cmodel_cycles == 0
            else (len(generated_tokens) - 1) * 100_000_000.0
            / decode_cmodel_cycles
        ),
        "staged_top1_match": actual_token == oracle_token,
        "semantic_validation": semantic_validation,
        "staged_cycle_budget": args.max_cycles,
        "staged_cycle_budget_met": budget_cycles <= args.max_cycles,
        "staged_simulated_token_s_at_100mhz": 100_000_000.0 / stream.cycles,
        "wall_seconds": wall_seconds,
    }
    if operators is not None:
        assert operator_counters is not None
        report["nonlinear_cmodel_counters"] = operator_counters
        report["nonlinear_cmodel_counters_by_kind"] = operators.counters_by_kind
        report["nonlinear_cmodel_invocations"] = dict(operators.invocations)
        report["nonlinear_worst_diagnostics"] = sorted(
            operators.diagnostics,
            key=lambda item: (
                float(item["cosine"]), -float(item["normalized_rmse"])
            ),
        )[:16]
        report["full_cmodel_cycles"] = full_cmodel_cycles
        report["full_cmodel_simulated_token_s_at_100mhz"] = (
            100_000_000.0 / full_cmodel_cycles
        )
    if args.verbose_diagnostics:
        report["first_linear_diagnostics"] = substitution.diagnostics[:14]
        report["worst_linear_diagnostics"] = sorted(
            substitution.diagnostics,
            key=lambda item: (float(item["cosine"]), -float(item["normalized_rmse"])),
        )[:12]
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not semantic_validation["passed"]:
        return 2
    return 0 if budget_cycles <= args.max_cycles else 3


if __name__ == "__main__":
    raise SystemExit(main())
