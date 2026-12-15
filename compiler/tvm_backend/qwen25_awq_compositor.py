#!/usr/bin/env python3
"""Compose all Qwen2.5-0.5B AWQ Linears into static NPU artifacts.

This is the model-level Linear compositor, not a complete transformer
frontend.  It consumes the audited AWQ safetensors manifest, dense activation
calibration, and the native W4A8 lowering.  Each output-column segment retains
all K groups, so INT32 bias prefill and ``accumulate_c`` remain inside one
assembler document.  The resulting weights, MQR1/bias parameters, JSONL
assembler documents, and concatenated cmd128 image contain no host tensor copy
or numerical fallback operation.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_safetensors_manifest import MANIFEST_FORMAT
from compiler.tvm_backend.awq_w4a8_lowering import (
    AwqGemmWeights,
    MatrixRequantProfileWindow,
    load_awq_gemm_safetensors,
    lower_awq_w4a8_linear,
)
from compiler.tvm_backend.qwen25_w4a8_calibration import (
    FORMAT as CALIBRATION_FORMAT,
    verify_calibration_hash,
)
from compiler.tvm_backend.quantization_contract import (
    MATRIX_REQUANT_SLOT_BYTES,
    MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS,
)


FORMAT = "transformer_npu.qwen25_awq_w4a8_composition.v1"
FORMAT_VERSION = 1
TOOL_VERSION = "1.1.0"
EXPECTED_LINEAR_COUNT = 168
EXPECTED_LAYER_COUNT = 24
PARAM_L1_BASE = 0x0000
PARAM_L1_LIMIT = 0x10000
ACTIVATION_L1_BASE = 0x10000
WEIGHT_L1_BASE = 0x14000
OUTPUT_L1_BASE = 0x60000
WEIGHT_BLOCK_BYTES = 128 * 1024
MQR1_BATCH_RECORDS = 38
MQR3_PROFILE_BANK_STARTS = {
    "int16": (256, 768),
    "int8": (384, 896),
}
MQR3_PROFILE_SLOTS = tuple(
    slot
    for dtype in ("int16", "int8")
    for start in MQR3_PROFILE_BANK_STARTS[dtype]
    for slot in range(start, start + MQR1_BATCH_RECORDS)
)
MAX_AUTO_DEPENDENCY_EVENTS = npu_assembler.MAX_EVENT_ID + 1
MAX_BASE_BINDING_REGION_BYTES = 1024 * 1024
# Vocabulary logits need one W4 scale per output channel.  Sharing a scale
# across a large vocabulary segment saves only a small profile transfer, but
# destroys the relative resolution of close logits.  The regular per-tile
# MQR profile path fits the event and 1 MiB binding limits for Qwen2.5, so the
# LM Head uses that path as well.
LM_HEAD_REQUANT_SCALE_COLUMNS = 1
LM_HEAD_SCALE_CORRECTION_FORMAT = "transformer_npu.qwen25_lm_head_scale_correction.v1"
_PROJECTION_ORDER = {
    "q_proj": 0,
    "k_proj": 1,
    "v_proj": 2,
    "o_proj": 3,
    "gate_proj": 4,
    "up_proj": 5,
    "down_proj": 6,
}


class Qwen25AwqCompositionError(ValueError):
    """The source artifacts cannot form a static full-model Linear package."""


def _read_json(source: str | Path | Mapping[str, Any], label: str) -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25AwqCompositionError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise Qwen25AwqCompositionError(f"{label} must be a JSON object")
    return value


def _positive_scale(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Qwen25AwqCompositionError(f"{location} must be a JSON number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen25AwqCompositionError(f"{location} must be positive and finite")
    return result


def _int_value(value: Any, location: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25AwqCompositionError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _linear_key(name: str) -> tuple[int, int]:
    fields = name.split(".")
    if len(fields) < 5 or fields[:2] != ["model", "layers"]:
        raise Qwen25AwqCompositionError(f"unsupported AWQ Linear name {name!r}")
    try:
        layer = int(fields[2])
    except ValueError as error:
        raise Qwen25AwqCompositionError(f"invalid layer index in {name!r}") from error
    projection = fields[-1]
    if projection not in _PROJECTION_ORDER:
        raise Qwen25AwqCompositionError(f"unsupported projection in {name!r}")
    return layer, _PROJECTION_ORDER[projection]


@dataclasses.dataclass(frozen=True)
class LinearPlan:
    name: str
    layer: int
    projection: str
    k: int
    n: int
    group_size: int
    group_count: int
    has_bias: bool
    activation_scale: float
    activation_zero_point: int
    output_scale: float
    output_zero_point: int
    output_dtype: str

    @property
    def tile_count(self) -> int:
        return (self.n + 15) // 16

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"tile_count": self.tile_count}


@dataclasses.dataclass(frozen=True)
class ModelCompositionPlan:
    manifest: dict[str, Any]
    calibration: dict[str, Any]
    linears: tuple[LinearPlan, ...]


class CompositionArtifactReader:
    """Read one generated segment without loading model-sized images.

    CPU references and runtime submitters use the returned file/offset ranges
    directly.  They must provide INT8 activation/output buffers for the two
    runtime bindings; weight and work bindings always refer to the AWQ-only
    files inside the composition directory.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()
        self.document = _read_json(
            self.directory / "composition.json", "composition manifest"
        )
        if self.document.get("format") != FORMAT:
            raise Qwen25AwqCompositionError("unsupported composition format")
        if not verify_composition_hash(self.document):
            raise Qwen25AwqCompositionError("composition SHA-256 is invalid")
        contract = self.document.get("execution_contract")
        if not isinstance(contract, Mapping) or contract.get("runtime_model") != "awq_int4_w4a8":
            raise Qwen25AwqCompositionError("composition is not an AWQ INT4/W4A8 runtime")
        segments = self.document.get("segments")
        if not isinstance(segments, list):
            raise Qwen25AwqCompositionError("composition has no segments array")

    def _segment(self, index: int) -> Mapping[str, Any]:
        segments = self.document["segments"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(segments):
            raise Qwen25AwqCompositionError("segment index is outside composition")
        segment = segments[index]
        if not isinstance(segment, Mapping):
            raise Qwen25AwqCompositionError("composition segment is invalid")
        return segment

    def _inside_path(self, filename: Any) -> Path:
        if not isinstance(filename, str) or not filename:
            raise Qwen25AwqCompositionError("artifact filename is invalid")
        path = (self.directory / filename).resolve()
        try:
            path.relative_to(self.directory)
        except ValueError as error:
            raise Qwen25AwqCompositionError("artifact path escapes composition") from error
        if not path.is_file():
            raise Qwen25AwqCompositionError(f"artifact file is missing: {filename}")
        return path

    def _read_range(self, descriptor: Any, label: str) -> bytes:
        if not isinstance(descriptor, Mapping):
            raise Qwen25AwqCompositionError(f"{label} descriptor is invalid")
        offset = _int_value(descriptor.get("offset"), f"{label}.offset", minimum=0)
        size = _int_value(descriptor.get("size_bytes"), f"{label}.size_bytes")
        path = self._inside_path(descriptor.get("file"))
        with path.open("rb") as stream:
            stream.seek(offset)
            value = stream.read(size)
        if len(value) != size:
            raise Qwen25AwqCompositionError(f"{label} range exceeds artifact file")
        return value

    def assembler_document(self, index: int) -> dict[str, Any]:
        descriptor = self._segment(index).get("assembler_document")
        value = self._read_range(descriptor, "assembler_document")
        if not value.endswith(b"\n"):
            raise Qwen25AwqCompositionError("assembler document lacks JSONL newline")
        expected = descriptor.get("sha256")
        if hashlib.sha256(value[:-1]).hexdigest() != expected:
            raise Qwen25AwqCompositionError("assembler document SHA-256 is invalid")
        try:
            document = json.loads(value)
        except json.JSONDecodeError as error:
            raise Qwen25AwqCompositionError("assembler document JSON is invalid") from error
        if not isinstance(document, dict):
            raise Qwen25AwqCompositionError("assembler document must be an object")
        return document

    def command_image(self, index: int) -> bytes:
        descriptor = self._segment(index).get("command_image")
        value = self._read_range(descriptor, "command_image")
        if hashlib.sha256(value).hexdigest() != descriptor.get("sha256"):
            raise Qwen25AwqCompositionError("command image SHA-256 is invalid")
        return value

    def static_base_binding(self, index: int, selector: str) -> tuple[Path, int, int]:
        segment = self._segment(index)
        bindings = segment.get("base_bindings")
        if not isinstance(bindings, Mapping) or selector not in ("weight", "work"):
            raise Qwen25AwqCompositionError("selector must be weight or work")
        binding = bindings.get(selector)
        if not isinstance(binding, Mapping):
            raise Qwen25AwqCompositionError(f"segment has no {selector} binding")
        offset = _int_value(
            binding.get("byte_offset"), f"base_bindings.{selector}.byte_offset", minimum=0
        )
        region_name = "weight_image" if selector == "weight" else "parameter_image"
        region = segment.get(region_name)
        if not isinstance(region, Mapping):
            raise Qwen25AwqCompositionError(f"segment has no {region_name}")
        size = _int_value(region.get("size_bytes"), f"{region_name}.size_bytes")
        return self._inside_path(binding.get("file")), offset, size


def plan_model_composition(
    awq_manifest: str | Path | Mapping[str, Any],
    calibration: str | Path | Mapping[str, Any],
    *,
    expected_linear_count: int = EXPECTED_LINEAR_COUNT,
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
) -> ModelCompositionPlan:
    """Validate manifest/calibration coverage before reading any tensor values."""

    manifest = _read_json(awq_manifest, "AWQ manifest")
    calibration_document = _read_json(calibration, "calibration")
    if manifest.get("format") != MANIFEST_FORMAT:
        raise Qwen25AwqCompositionError("unsupported AWQ manifest format")
    quantization = manifest.get("quantization")
    if (
        not isinstance(quantization, Mapping)
        or quantization.get("bits") != 4
        or quantization.get("packing") != "awq_gemm"
    ):
        raise Qwen25AwqCompositionError(
            "runtime checkpoint must use 4-bit AWQ GEMM packing"
        )
    if calibration_document.get("format") != CALIBRATION_FORMAT:
        raise Qwen25AwqCompositionError("unsupported calibration format")
    if not verify_calibration_hash(calibration_document):
        raise Qwen25AwqCompositionError("calibration SHA-256 is missing or invalid")
    raw_linears = manifest.get("quantized_linears")
    if not isinstance(raw_linears, list):
        raise Qwen25AwqCompositionError("AWQ manifest has no quantized_linears array")
    if len(raw_linears) != expected_linear_count:
        raise Qwen25AwqCompositionError(
            f"expected {expected_linear_count} AWQ Linears, observed {len(raw_linears)}"
        )
    raw_tensors = calibration_document.get("tensors")
    if not isinstance(raw_tensors, list):
        raise Qwen25AwqCompositionError("calibration has no tensors array")
    calibration_by_name: dict[str, Mapping[str, Any]] = {}
    for index, tensor in enumerate(raw_tensors):
        if not isinstance(tensor, Mapping) or not isinstance(tensor.get("name"), str):
            raise Qwen25AwqCompositionError(f"calibration tensors[{index}] is invalid")
        name = str(tensor["name"])
        if name in calibration_by_name:
            raise Qwen25AwqCompositionError(f"duplicate calibration tensor {name!r}")
        calibration_by_name[name] = tensor

    plans: list[LinearPlan] = []
    names: set[str] = set()
    for index, raw in enumerate(raw_linears):
        if not isinstance(raw, Mapping):
            raise Qwen25AwqCompositionError(f"quantized_linears[{index}] is invalid")
        name = raw.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise Qwen25AwqCompositionError(
                f"quantized_linears[{index}] has an invalid or duplicate name"
            )
        names.add(name)
        layer, _order = _linear_key(name)
        shape = raw.get("logical_shape")
        groups = raw.get("group_shape")
        if not isinstance(shape, Mapping) or not isinstance(groups, Mapping):
            raise Qwen25AwqCompositionError(f"{name} has no logical/group shape")
        k = _int_value(shape.get("k"), f"{name}.logical_shape.k")
        n = _int_value(shape.get("n"), f"{name}.logical_shape.n")
        group_size = _int_value(groups.get("size"), f"{name}.group_shape.size")
        group_count = _int_value(groups.get("count"), f"{name}.group_shape.count")
        if group_count != (k + group_size - 1) // group_size:
            raise Qwen25AwqCompositionError(f"{name} group count is inconsistent")
        input_tensor = calibration_by_name.get(f"{name}.input")
        output_tensor = calibration_by_name.get(f"{name}.output")
        if input_tensor is None or output_tensor is None:
            raise Qwen25AwqCompositionError(f"{name} lacks input/output calibration")
        input_quant = input_tensor.get("quantization")
        output_quant = output_tensor.get("quantization")
        if not isinstance(input_quant, Mapping) or not isinstance(output_quant, Mapping):
            raise Qwen25AwqCompositionError(f"{name} calibration quantization is invalid")
        input_zero = input_quant.get("zero_point")
        output_zero = output_quant.get("zero_point")
        if input_zero != 0 or output_zero != 0:
            raise Qwen25AwqCompositionError(
                f"{name} requires symmetric INT8 calibration zero_point=0"
            )
        plans.append(
            LinearPlan(
                name=name,
                layer=layer,
                projection=name.rsplit(".", 1)[-1],
                k=k,
                n=n,
                group_size=group_size,
                group_count=group_count,
                has_bias=raw.get("has_bias") is True,
                activation_scale=_positive_scale(
                    input_quant.get("scale"), f"{name}.input.scale"
                ),
                activation_zero_point=0,
                # W4A8 names the multiplier inputs.  Preserve decoder
                # projection results at INT16 so KV and residual state do
                # not lose another eight bits at every layer.  Each later
                # Matrix input is still requantized to INT8.
                output_scale=_positive_scale(
                    output_quant.get("scale"), f"{name}.output.scale"
                ) * (127.0 / 32767.0),
                output_zero_point=0,
                output_dtype="int16",
            )
        )
    plans.sort(key=lambda item: _linear_key(item.name))
    layers = {item.layer for item in plans}
    if len(layers) != expected_layer_count:
        raise Qwen25AwqCompositionError(
            f"expected {expected_layer_count} layers, observed {len(layers)}"
        )
    expected_layers = set(range(expected_layer_count))
    if layers != expected_layers:
        raise Qwen25AwqCompositionError("AWQ layer indices are not contiguous from zero")
    if expected_linear_count == expected_layer_count * len(_PROJECTION_ORDER):
        for layer in sorted(layers):
            projections = {
                item.projection for item in plans if item.layer == layer
            }
            if projections != set(_PROJECTION_ORDER):
                raise Qwen25AwqCompositionError(
                    f"layer {layer} does not contain all seven AWQ projections"
                )
    calibration_names = calibration_document.get("coverage", {}).get(
        "quantized_linear_names"
    )
    if isinstance(calibration_names, list) and set(calibration_names) != names:
        raise Qwen25AwqCompositionError(
            "AWQ manifest and calibration Linear name sets differ"
        )
    return ModelCompositionPlan(
        manifest=manifest,
        calibration=calibration_document,
        linears=tuple(plans),
    )


class _CheckpointReader:
    def __init__(self, checkpoint: str | Path) -> None:
        self.root = Path(checkpoint).resolve()
        self.default_file: Path | None = None
        self.weight_map: dict[str, str] = {}
        if self.root.is_file() and self.root.suffix == ".safetensors":
            self.default_file = self.root
            self.root = self.root.parent
        elif (self.root / "model.safetensors").is_file():
            self.default_file = self.root / "model.safetensors"
        elif (self.root / "model.safetensors.index.json").is_file():
            try:
                index = json.loads(
                    (self.root / "model.safetensors.index.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.weight_map = dict(index["weight_map"])
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
                raise Qwen25AwqCompositionError(
                    "invalid safetensors shard index"
                ) from error
        else:
            raise Qwen25AwqCompositionError("AWQ checkpoint safetensors is missing")

    def read(self, name: str) -> np.ndarray:
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise Qwen25AwqCompositionError("safetensors is required") from error
        if self.default_file is not None:
            path = self.default_file
        else:
            filename = self.weight_map.get(name)
            if filename is None:
                raise Qwen25AwqCompositionError(f"checkpoint tensor {name!r} is missing")
            path = self.root / filename
        try:
            with safe_open(path, framework="np") as handle:
                if name not in handle.keys():
                    raise Qwen25AwqCompositionError(
                        f"checkpoint tensor {name!r} is missing"
                    )
                return np.ascontiguousarray(handle.get_tensor(name))
        except OSError as error:
            raise Qwen25AwqCompositionError(f"cannot read checkpoint shard {path}") from error


class _BinaryImageWriter:
    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.digest = hashlib.sha256()
        self.offset = 0

    def align(self, alignment: int) -> None:
        padding = (-self.offset) % alignment
        if padding:
            self.append(bytes(padding))

    def append(self, value: bytes) -> tuple[int, int]:
        offset = self.offset
        self.stream.write(value)
        self.digest.update(value)
        self.offset += len(value)
        return offset, len(value)

    @property
    def sha256(self) -> str:
        return self.digest.hexdigest()


def _quantize_bias(values: np.ndarray | None, n: int, scale: float) -> np.ndarray:
    if values is None:
        return np.zeros((n,), dtype="<i4")
    bias = np.asarray(values, dtype=np.float64)
    if bias.shape != (n,) or not np.all(np.isfinite(bias)):
        raise Qwen25AwqCompositionError("Linear bias must be a finite vector of length N")
    rounded = np.rint(bias / scale)
    if np.any(rounded < -(1 << 31)) or np.any(rounded > (1 << 31) - 1):
        raise Qwen25AwqCompositionError("quantized Linear bias exceeds INT32")
    return np.ascontiguousarray(rounded.astype("<i4"))


def _calibrated_scale(calibration: Mapping[str, Any], name: str) -> float:
    tensors = calibration.get("tensors")
    if not isinstance(tensors, Sequence) or isinstance(tensors, (str, bytes)):
        raise Qwen25AwqCompositionError("calibration has no tensors array")
    for tensor in tensors:
        if isinstance(tensor, Mapping) and tensor.get("name") == name:
            quantization = tensor.get("quantization")
            if not isinstance(quantization, Mapping):
                break
            if quantization.get("zero_point") != 0:
                raise Qwen25AwqCompositionError(
                    f"{name} requires symmetric INT8 zero_point=0"
                )
            return _positive_scale(quantization.get("scale"), f"{name}.scale")
    raise Qwen25AwqCompositionError(f"calibration tensor {name!r} is missing")


def quantize_dense_symmetric_w4(
    values: np.ndarray,
    *,
    group_size: int,
    shared_output_columns: int = 1,
) -> AwqGemmWeights:
    """Offline-quantize an [N,K] dense projection into canonical [K,N] W4."""

    dense = np.asarray(values)
    if dense.ndim != 2 or dense.shape[0] <= 0 or dense.shape[1] <= 0:
        raise Qwen25AwqCompositionError("dense LM Head weight must be rank 2 [N,K]")
    if group_size <= 0 or group_size % 64 or dense.shape[1] % group_size:
        raise Qwen25AwqCompositionError(
            "dense LM Head K and group_size must form aligned complete groups"
        )
    if shared_output_columns <= 0:
        raise Qwen25AwqCompositionError(
            "shared_output_columns must be a positive integer"
        )
    if not np.all(np.isfinite(dense)):
        raise Qwen25AwqCompositionError("dense LM Head contains non-finite values")
    n, k = (int(value) for value in dense.shape)
    group_count = k // group_size
    codes = np.empty((k, n), dtype=np.uint8)
    scales = np.empty((group_count, n), dtype=np.float64)
    for group in range(group_count):
        first = group * group_size
        stop = first + group_size
        for output_first in range(0, n, shared_output_columns):
            output_stop = min(output_first + shared_output_columns, n)
            block = np.asarray(
                dense[output_first:output_stop, first:stop], dtype=np.float32
            )
            scale = np.max(np.abs(block)) / np.float32(7.0)
            scale = max(float(scale), float(np.finfo(np.float32).tiny))
            quantized = np.clip(np.rint(block / scale), -7, 7).astype(
                np.int8
            )
            codes[first:stop, output_first:output_stop] = (
                quantized.astype(np.int16) + 8
            ).astype(np.uint8).T
            scales[group, output_first:output_stop] = scale
    return AwqGemmWeights(
        codes=codes,
        zero_points=np.full((group_count, n), 8, dtype=np.uint8),
        scales=scales,
        group_size=group_size,
    )


def quantize_dense_affine_w4(
    values: np.ndarray,
    *,
    group_size: int,
    shared_output_columns: int = 1,
    optimize_mse: bool = True,
    clip_ratios: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80),
) -> AwqGemmWeights:
    """Offline-quantize an [N,K] dense projection into affine [K,N] W4.

    Uses the full 16-level unsigned [0, 15] AWQ grid with per-group per-column
    zero points (100% compatible with MQR1/MQR2/MQR3/MQR4, CModel, and RTL).
    When ``optimize_mse`` is true, evaluates clipping candidates and performs
    two alternating least-squares scale refinement steps per (group, block),
    selecting the lowest-MSE representation with positive finite FP32 scales.
    """

    dense = np.asarray(values)
    if dense.ndim != 2 or dense.shape[0] <= 0 or dense.shape[1] <= 0:
        raise Qwen25AwqCompositionError("dense LM Head weight must be rank 2 [N,K]")
    if group_size <= 0 or group_size % 64 or dense.shape[1] % group_size:
        raise Qwen25AwqCompositionError(
            "dense LM Head K and group_size must form aligned complete groups"
        )
    if shared_output_columns <= 0:
        raise Qwen25AwqCompositionError(
            "shared_output_columns must be a positive integer"
        )
    if not np.all(np.isfinite(dense)):
        raise Qwen25AwqCompositionError("dense LM Head contains non-finite values")
    ratios = tuple(float(r) for r in clip_ratios) if optimize_mse else (1.0,)
    if not ratios or any(not math.isfinite(r) or not 0.0 < r <= 1.0 for r in ratios):
        raise Qwen25AwqCompositionError("clip_ratios must be finite and in (0, 1]")

    n, k = (int(value) for value in dense.shape)
    group_count = k // group_size
    codes = np.empty((k, n), dtype=np.uint8)
    zero_points = np.empty((group_count, n), dtype=np.uint8)
    scales = np.empty((group_count, n), dtype=np.float32)
    tiny = float(np.finfo(np.float32).tiny)

    if shared_output_columns == 1:
        # Fast vectorized path across all N output columns simultaneously.
        w_t = np.asarray(dense, dtype=np.float32).T  # [K, N]
        for group in range(group_count):
            first = group * group_size
            stop = first + group_size
            block = w_t[first:stop].astype(np.float64)  # [G, N]
            w_min = np.minimum(np.min(block, axis=0), 0.0)
            w_max = np.maximum(np.max(block, axis=0), 0.0)
            abs_max = np.max(np.abs(block), axis=0)

            best_err = np.full(n, np.inf, dtype=np.float64)
            best_q = np.empty((group_size, n), dtype=np.uint8)
            best_z = np.empty(n, dtype=np.uint8)
            best_s = np.empty(n, dtype=np.float32)

            # Candidate family 1: affine [0, 15] with clipping ratios + LS scale refit
            for alpha in ratios:
                c_min = w_min * alpha
                c_max = w_max * alpha
                s_cand = np.maximum((c_max - c_min) / 15.0, tiny)
                z_cand = np.clip(np.rint(-c_min / s_cand), 0.0, 15.0).astype(np.uint8)
                z_f = z_cand.astype(np.float64)
                for _ in range(2 if optimize_mse else 0):
                    q_tmp = np.clip(
                        np.rint(block / s_cand[None, :]) + z_f[None, :], 0.0, 15.0
                    )
                    centered = q_tmp - z_f[None, :]
                    denom = np.sum(centered * centered, axis=0)
                    fitted = np.divide(
                        np.sum(block * centered, axis=0),
                        denom,
                        out=s_cand.copy(),
                        where=denom > 0.0,
                    )
                    s_cand = np.maximum(fitted, tiny)
                s_f32 = np.maximum(s_cand.astype(np.float32), np.float32(tiny))
                s_eval = s_f32.astype(np.float64)
                q_cand = np.clip(
                    np.rint(block / s_eval[None, :]) + z_f[None, :], 0.0, 15.0
                ).astype(np.uint8)
                recon = (q_cand.astype(np.float64) - z_f[None, :]) * s_eval[None, :]
                err = np.mean((block - recon) ** 2, axis=0)
                better = err < best_err
                best_err[better] = err[better]
                best_q[:, better] = q_cand[:, better]
                best_z[better] = z_cand[better]
                best_s[better] = s_f32[better]

            # Candidate family 2: symmetric zp=8 baseline guarantee (never regress)
            s_sym = np.maximum((abs_max / 7.0).astype(np.float32), np.float32(tiny))
            s_sym_eval = s_sym.astype(np.float64)
            q_sym = (
                np.clip(np.rint(block / s_sym_eval[None, :]), -7.0, 7.0).astype(np.int16)
                + 8
            ).astype(np.uint8)
            recon_sym = (q_sym.astype(np.float64) - 8.0) * s_sym_eval[None, :]
            err_sym = np.mean((block - recon_sym) ** 2, axis=0)
            better_sym = err_sym < best_err
            best_q[:, better_sym] = q_sym[:, better_sym]
            best_z[better_sym] = 8
            best_s[better_sym] = s_sym[better_sym]

            codes[first:stop] = best_q
            zero_points[group] = best_z
            scales[group] = best_s
    else:
        for group in range(group_count):
            first = group * group_size
            stop = first + group_size
            for output_first in range(0, n, shared_output_columns):
                output_stop = min(output_first + shared_output_columns, n)
                block = np.asarray(
                    dense[output_first:output_stop, first:stop], dtype=np.float64
                )
                w_min = min(float(np.min(block)), 0.0)
                w_max = max(float(np.max(block)), 0.0)
                best_err_s = math.inf
                best_q_s: np.ndarray | None = None
                best_z_s = 8
                best_s_s = np.float32(tiny)
                for alpha in ratios:
                    c_min = w_min * alpha
                    c_max = w_max * alpha
                    s_cand = max((c_max - c_min) / 15.0, tiny)
                    z_cand = int(np.clip(np.rint(-c_min / s_cand), 0.0, 15.0))
                    for _ in range(2 if optimize_mse else 0):
                        q_tmp = np.clip(np.rint(block / s_cand) + z_cand, 0.0, 15.0)
                        centered = q_tmp - z_cand
                        denom = float(np.sum(centered * centered))
                        if denom > 0.0:
                            s_cand = max(float(np.sum(block * centered)) / denom, tiny)
                    s_f32 = np.float32(max(float(np.float32(s_cand)), tiny))
                    q_cand = np.clip(
                        np.rint(block / float(s_f32)) + z_cand, 0.0, 15.0
                    ).astype(np.uint8)
                    recon = (q_cand.astype(np.float64) - z_cand) * float(s_f32)
                    err = float(np.mean((block - recon) ** 2))
                    if err < best_err_s:
                        best_err_s = err
                        best_q_s = q_cand
                        best_z_s = z_cand
                        best_s_s = s_f32
                assert best_q_s is not None
                codes[first:stop, output_first:output_stop] = best_q_s.T
                zero_points[group, output_first:output_stop] = best_z_s
                scales[group, output_first:output_stop] = best_s_s

    return AwqGemmWeights(
        codes=np.ascontiguousarray(codes),
        zero_points=np.ascontiguousarray(zero_points),
        scales=np.ascontiguousarray(scales, dtype=np.float32),
        group_size=group_size,
    )


def _load_lm_head_scale_correction(
    path: str | Path | None, *, vocab_size: int
) -> np.ndarray | None:
    """Load output-aware LM-head scale multipliers without changing W4 codes.

    The CPU reference applies this profile after per-output-channel W4
    quantization.  Static NPU composition must apply the same correction to
    its MQR profile scales; otherwise the SoC graph uses a different LM-head
    contract and can select a different first token.
    """
    if path is None:
        return None
    source = Path(path)
    try:
        with np.load(source.resolve(), allow_pickle=False) as archive:
            if "metadata_json" not in archive.files or "multipliers" not in archive.files:
                raise Qwen25AwqCompositionError(
                    "LM Head scale correction has no metadata or multipliers"
                )
            metadata = json.loads(str(archive["metadata_json"].item()))
            multipliers = np.asarray(archive["multipliers"], dtype=np.float64)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise Qwen25AwqCompositionError(
            f"cannot read LM Head scale correction {source}: {error}"
        ) from error
    if (
        not isinstance(metadata, dict)
        or metadata.get("format") != LM_HEAD_SCALE_CORRECTION_FORMAT
        or metadata.get("vocab_size") != vocab_size
        or multipliers.shape != (vocab_size,)
        or not np.all(np.isfinite(multipliers))
        or np.any(multipliers <= 0.0)
    ):
        raise Qwen25AwqCompositionError("LM Head scale correction profile is invalid")
    return np.ascontiguousarray(multipliers)


def _lm_head_plan(
    plan: ModelCompositionPlan,
    reader: _CheckpointReader,
    *,
    scale_correction: np.ndarray | None = None,
    output_dtype: str = "int16",
    quant_mode: str = "symmetric",
) -> tuple[LinearPlan, AwqGemmWeights]:
    if output_dtype not in ("int8", "int16"):
        raise Qwen25AwqCompositionError("LM Head output dtype must be int8 or int16")
    if quant_mode not in ("symmetric", "affine_mse"):
        raise Qwen25AwqCompositionError(
            "LM Head quant_mode must be 'symmetric' or 'affine_mse'"
        )
    group_size = _int_value(
        plan.manifest.get("quantization", {}).get("declared_group_size"),
        "manifest.quantization.declared_group_size",
    )
    quantizer = (
        quantize_dense_affine_w4
        if quant_mode == "affine_mse"
        else quantize_dense_symmetric_w4
    )
    weights = quantizer(
        reader.read("lm_head.weight"),
        group_size=group_size,
        shared_output_columns=LM_HEAD_REQUANT_SCALE_COLUMNS,
    )
    if scale_correction is not None:
        if scale_correction.shape != (weights.n,):
            raise Qwen25AwqCompositionError(
                "LM Head scale correction vocabulary size does not match checkpoint"
            )
        # Keep the native W4 codes/zero points intact.  Only the per-output
        # MQR scale is corrected, matching export_awq_cpu_package.py.
        weights = dataclasses.replace(
            weights,
            scales=np.ascontiguousarray(
                weights.scales * scale_correction[np.newaxis, :], dtype=np.float64
            ),
        )
    return (
        LinearPlan(
            name="lm_head",
            layer=EXPECTED_LAYER_COUNT,
            projection="lm_head",
            k=weights.k,
            n=weights.n,
            group_size=weights.group_size,
            group_count=weights.group_count,
            has_bias=False,
            activation_scale=_calibrated_scale(
                plan.calibration, "model.norm.output"
            ),
            activation_zero_point=0,
            # Match the public CPU package's INT16 logit scale. Keep the
            # calibrated physical range while resolving close vocabulary ties.
            output_scale=float(np.float32(
                _calibrated_scale(plan.calibration, "lm_head.output")
                * (127.0 / 32767.0 if output_dtype == "int16" else 1.0)
            )),
            output_zero_point=0,
            output_dtype=output_dtype,
        ),
        weights,
    )


def _tensor(
    addr: int,
    space: str,
    dtype: str,
    region_bytes: int,
    *,
    base_select: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "addr": addr,
        "space": space,
        "dtype": dtype,
        "region_bytes": region_bytes,
    }
    if base_select is not None:
        result["base_select"] = base_select
    return result


def _dma_operation(
    name: str,
    source: str,
    destination: str,
    count: int,
    depends_on: str | Sequence[str] | None,
) -> dict[str, Any]:
    dependencies = (
        []
        if depends_on is None
        else [depends_on]
        if isinstance(depends_on, str)
        else list(depends_on)
    )
    return {
        "name": name,
        "engine": "dma",
        "opcode": "COPY_1D",
        "depends_on": dependencies,
        "fields": {
            "common": {"src0": source, "dst": destination},
            "dma": {"shape": [count], "count": count},
        },
    }


def _matrix_operation(
    name: str,
    activation: str,
    weight: str,
    output: str,
    matrix_fields: Mapping[str, Any],
    depends_on: str | Sequence[str],
) -> dict[str, Any]:
    fields = dict(matrix_fields)
    dependencies = (
        [depends_on] if isinstance(depends_on, str) else list(depends_on)
    )
    return {
        "name": name,
        "engine": "matrix",
        "opcode": "DIRECT_GEMM",
        "depends_on": dependencies,
        "fields": {
            "common": {"src0": activation, "src1": weight, "dst": output},
            "matrix": fields,
        },
    }


def _tiles_per_segment(group_count: int, *, shared_requant: bool) -> int:
    # Activation, bias and the LM-head shared MQR1 table are segment-level.
    # Adjacent output tiles share a resident weight block.  Count one DMA per
    # block while retaining a conservative allowance for segment-level work.
    # Allow for activation, bias/shared-profile, and final output transfers.
    # Weight and profile transfers are block-level after resident packing.
    fixed_operations = 4
    grouped_matrix_count = math.ceil(group_count / MQR1_BATCH_RECORDS)
    weight_bytes_per_tile = group_count * 1024
    tiles_per_weight_block = max(1, WEIGHT_BLOCK_BYTES // weight_bytes_per_tile)
    # The persistent CModel and staged SoC package expose each relocatable
    # base through a 1 MiB window.  A W4A8 output tile occupies 1024 bytes per
    # K=128 AWQ group, so keep every segment's weight image inside one window.
    binding_limited = MAX_BASE_BINDING_REGION_BYTES // (group_count * 1024)
    if shared_requant:
        shared_tiles = (MAX_AUTO_DEPENDENCY_EVENTS - 3) // 2
        if binding_limited < shared_tiles:
            raise Qwen25AwqCompositionError(
                "LM Head shared-requant segment exceeds its weight window"
            )
        return shared_tiles
    count = binding_limited
    while count > 0:
        block_count = math.ceil(count / tiles_per_weight_block)
        operation_count = (
            fixed_operations
            + count * grouped_matrix_count
            + block_count * (1 if shared_requant else 2)
        )
        if operation_count <= MAX_AUTO_DEPENDENCY_EVENTS:
            break
        count -= 1
    if count < 1:
        raise Qwen25AwqCompositionError(
            "one output tile exceeds assembler dependency-event capacity"
        )
    return count


def _canonical_json(document: Mapping[str, Any], *, indent: int | None = None) -> str:
    separators = (",", ":") if indent is None else None
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        indent=indent,
        separators=separators,
        allow_nan=False,
    )


def _sha256_json(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(document).encode("utf-8")).hexdigest()


def verify_composition_hash(document: Mapping[str, Any]) -> bool:
    expected = document.get("composition_sha256")
    if not isinstance(expected, str):
        return False
    unhashed = dict(document)
    unhashed.pop("composition_sha256", None)
    return expected == _sha256_json(unhashed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_l1_contract(
    maximum_k: int, maximum_weight_l1_bytes: int, maximum_n: int
) -> None:
    regions = [
        ("parameter_window", PARAM_L1_BASE, PARAM_L1_LIMIT),
        ("activation", ACTIVATION_L1_BASE, ACTIVATION_L1_BASE + maximum_k),
        ("weight", WEIGHT_L1_BASE, WEIGHT_L1_BASE + maximum_weight_l1_bytes),
        (
            "output_tiles",
            OUTPUT_L1_BASE,
            OUTPUT_L1_BASE + ((maximum_n + 15) // 16) * 64,
        ),
    ]
    for index, (name, start, stop) in enumerate(regions):
        if start < 0 or stop <= start or stop > (1 << 20):
            raise Qwen25AwqCompositionError(f"invalid L1 region {name}")
        for other_name, other_start, other_stop in regions[:index]:
            if max(start, other_start) < min(stop, other_stop):
                raise Qwen25AwqCompositionError(
                    f"L1 regions {other_name} and {name} overlap"
                )


def _segment_document(
    *,
    plan: LinearPlan,
    lowering: Any,
    tile_starts: Sequence[int],
    bias: np.ndarray,
    weight_writer: _BinaryImageWriter,
    parameter_writer: _BinaryImageWriter,
    segment_name: str,
    load_activation: bool,
    shared_requant: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    record_bytes = lowering.requant_record_bytes
    record_slots = lowering.requant_record_slots
    profile_bank_starts = MQR3_PROFILE_BANK_STARTS[plan.output_dtype]
    profile_banks = tuple(
        tuple(
            range(
                start,
                start + MQR1_BATCH_RECORDS
                * MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS,
                MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS,
            )
        )
        for start in profile_bank_starts
    )
    weight_writer.align(64)
    parameter_writer.align(64)
    weight_start = weight_writer.offset
    parameter_start = parameter_writer.offset
    tensors: dict[str, dict[str, Any]] = {
        "activation_ddr": _tensor(
            0, "ddr", "int8", plan.k, base_select="input"
        ),
        "activation_l1": _tensor(
            ACTIVATION_L1_BASE, "l1", "int8", plan.k
        ),
    }
    operations: list[dict[str, Any]] = []
    activation_operation = f"{segment_name}.activation_dma"
    if load_activation:
        operations.append(
            _dma_operation(
                activation_operation,
                "activation_ddr",
                "activation_l1",
                plan.k,
                None,
            )
        )
    previous = activation_operation if load_activation else None
    matrix_by_tile_group = {
        (command.column_start, command.group_index): command
        for command in lowering.matrix_commands
    }
    dma_by_matrix = {
        matrix.name: dma
        for dma, matrix in zip(
            lowering.parameter_dmas, lowering.matrix_commands, strict=True
        )
    }
    operation_counts = {
        "activation_dma": int(load_activation),
        "bias_dma": int(plan.has_bias),
        "weight_dma": 0,
        "mqr1_dma": 0,
        "direct_gemm": 0,
        "output_dma": 0,
    }
    weight_ranges: dict[tuple[int, int], tuple[int, int]] = {}
    tile_weight_ranges: dict[int, tuple[int, int]] = {}
    for column_start in tile_starts:
        tile_weight_start = weight_writer.offset
        for group_index in range(plan.group_count):
            command = matrix_by_tile_group[(column_start, group_index)]
            weight_bytes = lowering.packed_weight[
                command.b_byte_offset : command.b_byte_offset + command.b_region_bytes
            ]
            weight_global_offset, weight_size = weight_writer.append(weight_bytes)
            weight_ranges[(column_start, group_index)] = (
                weight_global_offset - weight_start,
                weight_size,
            )
        tile_weight_ranges[column_start] = (
            tile_weight_start - weight_start,
            weight_writer.offset - tile_weight_start,
        )
    first_tile = tile_starts[0] // 16
    if plan.has_bias:
        bias_start = parameter_writer.offset
        for column_start in tile_starts:
            command_n = min(16, plan.n - column_start)
            padded_bias = np.zeros((16,), dtype="<i4")
            padded_bias[:command_n] = bias[column_start : column_start + command_n]
            parameter_writer.append(padded_bias.tobytes())
        bias_bytes = parameter_writer.offset - bias_start
        tensors["bias_ddr"] = _tensor(
            bias_start - parameter_start,
            "ddr",
            "int32",
            bias_bytes,
            base_select="work",
        )
        tensors["bias_l1"] = _tensor(
            OUTPUT_L1_BASE + first_tile * 64,
            "l1",
            "int32",
            bias_bytes,
        )
        bias_operation = f"{segment_name}.bias_dma"
        operations.append(
            _dma_operation(
                bias_operation,
                "bias_ddr",
                "bias_l1",
                bias_bytes // 4,
                previous,
            )
        )
        previous = bias_operation
    weight_blocks: list[tuple[int, int, int, int]] = []
    block_first_position = 0
    block_offset = tile_weight_ranges[tile_starts[0]][0]
    block_bytes = 0
    for tile_position, column_start in enumerate(tile_starts):
        tile_offset, tile_bytes = tile_weight_ranges[column_start]
        if tile_bytes > WEIGHT_BLOCK_BYTES:
            raise Qwen25AwqCompositionError(
                f"{plan.name} weight tile requires {tile_bytes} bytes, "
                f"exceeding the {WEIGHT_BLOCK_BYTES}-byte resident block"
            )
        if block_bytes and block_bytes + tile_bytes > WEIGHT_BLOCK_BYTES:
            weight_blocks.append(
                (block_first_position, tile_position, block_offset, block_bytes)
            )
            block_first_position = tile_position
            block_offset = tile_offset
            block_bytes = 0
        if tile_offset != block_offset + block_bytes:
            raise AssertionError("weight tiles are not contiguous inside a segment")
        block_bytes += tile_bytes
    weight_blocks.append(
        (block_first_position, len(tile_starts), block_offset, block_bytes)
    )
    tile_block: dict[int, int] = {}
    for block_index, (first_position, stop_position, _, _) in enumerate(weight_blocks):
        for tile_position in range(first_position, stop_position):
            tile_block[tile_position] = block_index
    maximum_block_weight_bytes = max(block[3] for block in weight_blocks)
    weight_buffer_stride = (
        (maximum_block_weight_bytes + 63) // 64
    ) * 64
    # The static full-token linker uses the low parameter window for Complex
    # constants and places the LM-head activation at 0x6000.  Keep the shared
    # MQR3 sequence in the upper ultra-compact bank so its format-select bit is
    # set without aliasing either region.
    shared_profile_slot = profile_bank_starts[1]
    if shared_requant:
        shared_record_start = parameter_writer.offset
        reference_tile = tile_starts[0]
        for group_index in range(plan.group_count):
            reference = matrix_by_tile_group[(reference_tile, group_index)]
            record_start = dma_by_matrix[reference.name].record_index * record_bytes
            record = lowering.mqr1_ddr_image[
                record_start : record_start + record_bytes
            ]
            for column_start in tile_starts[1:]:
                candidate = matrix_by_tile_group[(column_start, group_index)]
                candidate_start = (
                    dma_by_matrix[candidate.name].record_index
                    * record_bytes
                )
                if lowering.mqr1_ddr_image[
                    candidate_start : candidate_start + record_bytes
                ] != record:
                    raise Qwen25AwqCompositionError(
                        f"{plan.name} group {group_index} is not shareable across output tiles"
                    )
            parameter_writer.append(record)
        shared_record_bytes = parameter_writer.offset - shared_record_start
        tensors["mqr1_shared_ddr"] = _tensor(
            shared_record_start - parameter_start,
            "ddr",
            "int8",
            shared_record_bytes,
            base_select="work",
        )
        tensors["mqr1_shared_l1"] = _tensor(
            PARAM_L1_BASE + shared_profile_slot * MATRIX_REQUANT_SLOT_BYTES,
            "l1",
            "int8",
            shared_record_bytes,
        )
        shared_operation = f"{segment_name}.mqr1_shared_dma"
        operations.append(
            _dma_operation(
                shared_operation,
                "mqr1_shared_ddr",
                "mqr1_shared_l1",
                shared_record_bytes,
                previous,
            )
        )
        operation_counts["mqr1_dma"] = 1
        previous = shared_operation
    tile_profile_ranges: dict[int, tuple[int, int]] = {}
    block_profile_ranges: dict[int, tuple[int, int]] = {}
    if not shared_requant:
        for column_start in tile_starts:
            tile_profile_start = parameter_writer.offset
            for group_index in range(plan.group_count):
                command = matrix_by_tile_group[(column_start, group_index)]
                dma = dma_by_matrix[command.name]
                record_start = (
                    dma.record_index * record_bytes
                )
                parameter_writer.append(
                    lowering.mqr1_ddr_image[
                        record_start : record_start + record_bytes
                    ]
                )
            tile_profile_ranges[column_start] = (
                tile_profile_start - parameter_start,
                parameter_writer.offset - tile_profile_start,
            )
        for block_index, (first_position, stop_position, _, _) in enumerate(
            weight_blocks
        ):
            first_offset, _ = tile_profile_ranges[tile_starts[first_position]]
            last_offset, last_bytes = tile_profile_ranges[
                tile_starts[stop_position - 1]
            ]
            block_bytes = last_offset + last_bytes - first_offset
            if block_bytes > 170 * record_bytes:
                raise Qwen25AwqCompositionError(
                    f"{plan.name} profile block requires {block_bytes} bytes"
                )
            block_profile_ranges[block_index] = (first_offset, block_bytes)
    last_dma_operation = previous
    last_weight_operation = previous
    last_matrix_operation: str | None = None
    weight_bank_last_matrix: list[str | None] = [None, None]
    profile_bank_last_matrix: list[str | None] = [None, None]
    active_profile_slots = (
        tuple(
            shared_profile_slot + group_index * record_slots
            for group_index in range(plan.group_count)
        )
        if shared_requant else profile_banks[0]
    )
    active_batch_operation = previous
    block_operation_starts: list[int] = []
    block_preload_counts: list[int] = []
    active_weight_operation: str | None = None
    for tile_position, column_start in enumerate(tile_starts):
        tile = column_start // 16
        block_index = tile_block[tile_position]
        block_first_position, block_stop_position, block_offset, block_bytes = (
            weight_blocks[block_index]
        )
        weight_bank = block_index % 2
        tile_tag = f"t{tile}"
        if tile_position == block_first_position:
            block_operation_starts.append(len(operations))
            block_preload_counts.append(1 if shared_requant else 2)
            block_tag = f"wb{block_index}"
            weight_ddr = f"weight_ddr_{block_tag}"
            weight_l1 = f"weight_l1_{block_tag}"
            tensors[weight_ddr] = _tensor(
                block_offset,
                "ddr",
                "int8",
                block_bytes,
                base_select="weight",
            )
            tensors[weight_l1] = _tensor(
                WEIGHT_L1_BASE + weight_bank * weight_buffer_stride,
                "l1",
                "int8",
                block_bytes,
            )
            active_weight_operation = f"{segment_name}.{block_tag}.weight_dma"
            weight_dependencies: list[str] = []
            if last_weight_operation is not None:
                weight_dependencies.append(last_weight_operation)
            if weight_bank_last_matrix[weight_bank] is not None:
                weight_dependencies.append(weight_bank_last_matrix[weight_bank])
            operations.append(
                _dma_operation(
                    active_weight_operation,
                    weight_ddr,
                    weight_l1,
                    block_bytes,
                    weight_dependencies,
                )
            )
            operation_counts["weight_dma"] += 1
            last_weight_operation = active_weight_operation
            last_dma_operation = active_weight_operation
            if not shared_requant:
                profile_offset, profile_bytes = block_profile_ranges[block_index]
                profile_bank = block_index % 2
                profile_tag = f"pb{block_index}"
                profile_ddr = f"mqr1_ddr_{profile_tag}"
                profile_l1 = f"mqr1_l1_{profile_tag}"
                profile_slot = profile_bank_starts[profile_bank]
                tensors[profile_ddr] = _tensor(
                    profile_offset,
                    "ddr",
                    "int8",
                    profile_bytes,
                    base_select="work",
                )
                tensors[profile_l1] = _tensor(
                    PARAM_L1_BASE + profile_slot * 64,
                    "l1",
                    "int8",
                    profile_bytes,
                )
                active_batch_operation = f"{segment_name}.{profile_tag}.mqr1_dma"
                profile_dependencies = [last_dma_operation]
                if profile_bank_last_matrix[profile_bank] is not None:
                    profile_dependencies.append(
                        profile_bank_last_matrix[profile_bank]
                    )
                operations.append(
                    _dma_operation(
                        active_batch_operation,
                        profile_ddr,
                        profile_l1,
                        profile_bytes,
                        profile_dependencies,
                    )
                )
                operation_counts["mqr1_dma"] += 1
                last_dma_operation = active_batch_operation
                active_profile_slots = tuple(
                    profile_slot + record_index * record_slots
                    for record_index in range(
                        profile_bytes // record_bytes
                    )
                )
        if active_weight_operation is None:
            raise AssertionError("weight block DMA was not emitted")
        output_i32 = f"output_i32_{tile_tag}"
        tensors[output_i32] = _tensor(
            OUTPUT_L1_BASE + tile * 64, "l1", "int32", 64
        )
        tile_profile_record_base = 0
        if not shared_requant:
            block_profile_offset, _ = block_profile_ranges[block_index]
            tile_profile_offset, _ = tile_profile_ranges[column_start]
            tile_profile_record_base = (
                tile_profile_offset - block_profile_offset
            ) // record_bytes
        group_index = 0
        while group_index < plan.group_count:
            batch_records = min(
                MQR1_BATCH_RECORDS, plan.group_count - group_index
            )
            first_command = matrix_by_tile_group[(column_start, group_index)]
            last_group = group_index + batch_records - 1
            last_command = matrix_by_tile_group[(column_start, last_group)]
            first_weight_offset, _ = weight_ranges[(column_start, group_index)]
            last_weight_offset, last_weight_size = weight_ranges[
                (column_start, last_group)
            ]
            weight_size = (
                last_weight_offset + last_weight_size - first_weight_offset
            )
            group_tag = f"{tile_tag}_g{group_index}_{last_group}"
            weight_l1_matrix = f"weight_l1_matrix_{group_tag}"
            activation_group = f"activation_l1_{group_tag}"
            output_group = f"output_l1_{group_tag}"
            tensors[weight_l1_matrix] = _tensor(
                WEIGHT_L1_BASE
                + weight_bank * weight_buffer_stride
                + first_weight_offset
                - block_offset,
                "l1",
                "int4",
                weight_size,
            )
            tensors[activation_group] = _tensor(
                ACTIVATION_L1_BASE + first_command.k_start,
                "l1",
                "int8",
                batch_records * first_command.a_region_bytes,
            )
            tensors[output_group] = _tensor(
                OUTPUT_L1_BASE + tile * 64,
                "l1",
                last_command.output_dtype,
                64,
            )
            matrix_operation = f"{segment_name}.{group_tag}.direct_gemm"
            matrix_fields = first_command.as_dict()["matrix"]
            matrix_fields["k"] = batch_records * first_command.k
            matrix_fields["requant_profile"] = active_profile_slots[
                group_index
                if shared_requant
                else tile_profile_record_base + group_index
            ]
            matrix_fields["accumulate_c"] = (
                first_command.accumulate_c or plan.has_bias
            )
            if batch_records > 1:
                matrix_fields["awq_grouped_requant"] = True
            matrix_dependencies: list[str] = []
            if (
                shared_requant
                and tile_position == block_first_position
                and group_index == 0
            ):
                matrix_dependencies.append(active_weight_operation)
            if not shared_requant:
                matrix_dependencies.append(active_batch_operation)
            if last_matrix_operation is not None:
                matrix_dependencies.append(last_matrix_operation)
            operations.append(
                _matrix_operation(
                    matrix_operation,
                    activation_group,
                    weight_l1_matrix,
                    output_group,
                    matrix_fields,
                    matrix_dependencies,
                )
            )
            operation_counts["direct_gemm"] += 1
            last_matrix_operation = matrix_operation
            group_index += batch_records
        if tile_position + 1 == block_stop_position:
            weight_bank_last_matrix[weight_bank] = last_matrix_operation
            if not shared_requant:
                profile_bank_last_matrix[weight_bank] = last_matrix_operation

    # Keep the next resident weight block visible inside the small scheduler.
    # A block contains several adjacent output tiles.  Reorder the next block
    # DMA immediately after the current block's first matrix command, allowing
    # the two 128 KiB L1 buffers to overlap transfer and compute.
    if len(block_operation_starts) > 1:
        prefix = operations[: block_operation_starts[0]]
        operation_blocks: list[list[dict[str, Any]]] = []
        for block_index, start in enumerate(block_operation_starts):
            stop = (
                block_operation_starts[block_index + 1]
                if block_index + 1 < len(block_operation_starts)
                else len(operations)
            )
            operation_blocks.append(operations[start:stop])
        reordered = prefix + operation_blocks[0][: block_preload_counts[0]]
        for block_index, block in enumerate(operation_blocks):
            body = block[block_preload_counts[block_index] :]
            first_matrix = next(
                index
                for index, operation in enumerate(body)
                if operation["engine"] == "matrix"
            )
            reordered.extend(body[: first_matrix + 1])
            if block_index + 1 < len(operation_blocks):
                reordered.extend(
                    operation_blocks[block_index + 1][
                        : block_preload_counts[block_index + 1]
                    ]
                )
            reordered.extend(body[first_matrix + 1 :])
        operations = reordered

    if len(operations) - 1 > MAX_AUTO_DEPENDENCY_EVENTS:
        raise Qwen25AwqCompositionError(
            f"segment {segment_name} exceeds assembler dependency-event capacity"
        )
    document = {
        "schema_version": 1,
        "target": {
            "axi_addr_bits": npu_assembler.AXI_ADDR_BITS,
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
        },
        "tensors": tensors,
        "operations": operations,
        "compositor": {
            "format": FORMAT,
            "linear": plan.name,
            "columns": [tile_starts[0], min(plan.n, tile_starts[-1] + 16)],
            "parameter_l1_base": PARAM_L1_BASE,
            "parameter_l1_limit": PARAM_L1_LIMIT,
            "requires_runtime_base_bindings": ["input", "weight", "work", "output"],
        },
    }
    segment = {
        "name": segment_name,
        "columns": document["compositor"]["columns"],
        "operation_count": len(operations),
        "operation_counts": operation_counts,
        "weight_image": {
            "offset": weight_start,
            "size_bytes": weight_writer.offset - weight_start,
        },
        "weight_l1": {
            "base": WEIGHT_L1_BASE,
            "buffer_count": 2,
            "buffer_stride_bytes": weight_buffer_stride,
            "bytes": 2 * weight_buffer_stride,
        },
        "parameter_image": {
            "offset": parameter_start,
            "size_bytes": parameter_writer.offset - parameter_start,
        },
        "matrix_requant": lowering.parameter_contract(),
        "runtime_io": {
            "activation": {
                "dtype": "int8",
                "elements": plan.k,
                "scale": plan.activation_scale,
                "zero_point": plan.activation_zero_point,
            },
            "output": {
                "dtype": plan.output_dtype,
                "elements": plan.n,
                "scale": plan.output_scale,
                "zero_point": plan.output_zero_point,
            },
        },
        "output_l1": {
            "base": OUTPUT_L1_BASE,
            "tile_stride_bytes": 64,
            "layout": "global_n_tile_compact_c",
        },
        "activation_l1_residency": {
            "base": ACTIVATION_L1_BASE,
            "loaded_by_this_segment": load_activation,
            "required_from_previous_segment": not load_activation,
        },
    }
    return document, segment


def compose_model(
    checkpoint: str | Path,
    awq_manifest: str | Path | Mapping[str, Any],
    calibration: str | Path | Mapping[str, Any],
    output_directory: str | Path,
    *,
    expected_linear_count: int = EXPECTED_LINEAR_COUNT,
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
    include_lm_head: bool = False,
    lm_head_scale_correction: str | Path | None = None,
    lm_head_output_dtype: str = "int16",
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Write deterministic segmented images and assembler documents."""

    plan = plan_model_composition(
        awq_manifest,
        calibration,
        expected_linear_count=expected_linear_count,
        expected_layer_count=expected_layer_count,
    )
    checkpoint_path = Path(checkpoint).resolve()
    reader = _CheckpointReader(checkpoint_path)
    if not isinstance(include_lm_head, bool):
        raise Qwen25AwqCompositionError("include_lm_head must be a boolean")
    if lm_head_scale_correction is not None and not include_lm_head:
        raise Qwen25AwqCompositionError(
            "LM Head scale correction requires --include-lm-head"
        )
    correction = None
    correction_sha256 = None
    if include_lm_head and lm_head_scale_correction is not None:
        correction = _load_lm_head_scale_correction(
            lm_head_scale_correction, vocab_size=reader.read("lm_head.weight").shape[0]
        )
        correction_sha256 = _sha256_file(Path(lm_head_scale_correction).resolve())
    lm_head = (
        _lm_head_plan(plan, reader, scale_correction=correction, output_dtype=lm_head_output_dtype)
        if include_lm_head
        else None
    )
    emitted_linears = plan.linears + (() if lm_head is None else (lm_head[0],))
    destination = Path(output_directory).resolve()
    if destination.exists() and not replace_existing:
        raise Qwen25AwqCompositionError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=destination.name + ".", dir=str(destination.parent))
    )
    weights_path = staging / "weights.w4.bin"
    parameters_path = staging / "parameters.mqr1_bias_i32.bin"
    documents_path = staging / "segments.npuasm.jsonl"
    commands_path = staging / "segments.cmd128.bin"
    linears_output: list[dict[str, Any]] = []
    segments_output: list[dict[str, Any]] = []
    total_operations: dict[str, int] = {}
    try:
        with (
            weights_path.open("wb") as weight_stream,
            parameters_path.open("wb") as parameter_stream,
            documents_path.open("w", encoding="utf-8", newline="\n") as document_stream,
            commands_path.open("wb") as command_stream,
        ):
            weight_writer = _BinaryImageWriter(weight_stream)
            parameter_writer = _BinaryImageWriter(parameter_stream)
            command_writer = _BinaryImageWriter(command_stream)
            document_offset = 0
            maximum_k = 0
            maximum_weight_l1_bytes = 0
            maximum_n = 0
            for linear_index, linear in enumerate(emitted_linears):
                linear_weights = (
                    lm_head[1]
                    if lm_head is not None and linear.name == "lm_head"
                    else load_awq_gemm_safetensors(
                        checkpoint_path, linear.name, group_size=linear.group_size
                    )
                )
                lowering = lower_awq_w4a8_linear(
                    linear.name,
                    linear_weights,
                    activation_scale=linear.activation_scale,
                    activation_zero_point=linear.activation_zero_point,
                    output_scale=linear.output_scale,
                    output_zero_point=linear.output_zero_point,
                    output_dtype=linear.output_dtype,
                    parameter_ddr_base=0,
                    profile_window=MatrixRequantProfileWindow(
                        PARAM_L1_BASE, PARAM_L1_LIMIT
                    ),
                    profile_slots=tuple(
                        range(
                            MQR3_PROFILE_BANK_STARTS[linear.output_dtype][0],
                            MQR3_PROFILE_BANK_STARTS[linear.output_dtype][0]
                            + MQR1_BATCH_RECORDS,
                        )
                    ),
                    compact_requant_profile=True,
                    ultra_compact_requant_profile=True,
                )
                if lowering.k != linear.k or lowering.n != linear.n:
                    raise Qwen25AwqCompositionError(
                        f"{linear.name} checkpoint shape differs from manifest"
                    )
                raw_bias = (
                    reader.read(f"{linear.name}.bias") if linear.has_bias else None
                )
                quantized_bias = _quantize_bias(
                    raw_bias, linear.n, linear.output_scale
                )
                linear_weight_start = weight_writer.offset
                linear_parameter_start = parameter_writer.offset
                linear_command_start = command_writer.offset
                linear_document_start = document_offset
                linear_segments: list[int] = []
                tile_starts = list(range(0, linear.n, 16))
                shared_requant = False
                segment_tile_count = _tiles_per_segment(
                    linear.group_count, shared_requant=shared_requant
                )
                extracted_weight_bytes = 0
                extracted_record_bytes = 0
                for first in range(0, len(tile_starts), segment_tile_count):
                    selected_tiles = tile_starts[first : first + segment_tile_count]
                    segment_index = len(segments_output)
                    segment_prefix = (
                        "lm_head" if linear.name == "lm_head"
                        else f"l{linear.layer}_{linear.projection}"
                    )
                    segment_name = (
                        f"{segment_prefix}_c{selected_tiles[0]}_"
                        f"{min(linear.n, selected_tiles[-1] + 16)}"
                    )
                    document, segment = _segment_document(
                        plan=linear,
                        lowering=lowering,
                        tile_starts=selected_tiles,
                        bias=quantized_bias,
                        weight_writer=weight_writer,
                        parameter_writer=parameter_writer,
                        segment_name=segment_name,
                        load_activation=first == 0,
                        shared_requant=shared_requant,
                    )
                    maximum_weight_l1_bytes = max(
                        maximum_weight_l1_bytes,
                        int(segment["weight_l1"]["bytes"]),
                    )
                    try:
                        compiled, command_image = npu_assembler.compile_document(document)
                    except npu_assembler.CompileError as error:
                        raise Qwen25AwqCompositionError(
                            f"assembler rejected {segment_name}: {error}"
                        ) from error
                    if len(compiled) != len(document["operations"]):
                        raise AssertionError("assembler dropped compositor operations")
                    encoded_document = _canonical_json(document) + "\n"
                    encoded_bytes = encoded_document.encode("utf-8")
                    document_stream.write(encoded_document)
                    segment["assembler_document"] = {
                        "file": documents_path.name,
                        "offset": document_offset,
                        "size_bytes": len(encoded_bytes),
                        "sha256": hashlib.sha256(encoded_bytes[:-1]).hexdigest(),
                    }
                    document_offset += len(encoded_bytes)
                    command_offset, command_size = command_writer.append(command_image)
                    segment["command_image"] = {
                        "file": commands_path.name,
                        "offset": command_offset,
                        "size_bytes": command_size,
                        "command_count": len(compiled),
                        "sha256": hashlib.sha256(command_image).hexdigest(),
                    }
                    for key, value in segment["operation_counts"].items():
                        total_operations[key] = total_operations.get(key, 0) + int(value)
                    extracted_weight_bytes += int(segment["weight_image"]["size_bytes"])
                    extracted_record_bytes += (
                        linear.group_count
                        * (1 if shared_requant else len(selected_tiles))
                        * lowering.requant_record_bytes
                    )
                    segment["linear_index"] = linear_index
                    segment["base_bindings"] = {
                        "input": {"kind": "runtime_activation", "byte_offset": 0},
                        "weight": {
                            "file": weights_path.name,
                            "byte_offset": segment["weight_image"]["offset"],
                        },
                        "work": {
                            "file": parameters_path.name,
                            "byte_offset": segment["parameter_image"]["offset"],
                        },
                        "output": {"kind": "runtime_output", "byte_offset": 0},
                    }
                    linear_segments.append(segment_index)
                    segments_output.append(segment)
                if extracted_weight_bytes != len(lowering.packed_weight):
                    raise Qwen25AwqCompositionError(
                        f"{linear.name} packed-weight byte accounting failed"
                    )
                expected_record_bytes = (
                    linear.group_count * len(linear_segments)
                    * lowering.requant_record_bytes
                    if shared_requant
                    else len(lowering.mqr1_ddr_image)
                )
                if extracted_record_bytes != expected_record_bytes:
                    raise Qwen25AwqCompositionError(
                        f"{linear.name} MQR1 byte accounting failed"
                    )
                linears_output.append(
                    linear.as_dict()
                    | {
                        "segments": linear_segments,
                        "artifact_ranges": {
                            "weights": {
                                "offset": linear_weight_start,
                                "size_bytes": weight_writer.offset - linear_weight_start,
                            },
                            "parameters": {
                                "offset": linear_parameter_start,
                                "size_bytes": parameter_writer.offset
                                - linear_parameter_start,
                            },
                            "commands": {
                                "offset": linear_command_start,
                                "size_bytes": command_writer.offset - linear_command_start,
                            },
                            "documents": {
                                "offset": linear_document_start,
                                "size_bytes": document_offset - linear_document_start,
                            },
                        },
                        "bias": {
                            "checkpoint_tensor": (
                                f"{linear.name}.bias" if linear.has_bias else None
                            ),
                            "prefill_dtype": "int32",
                            "prefill_scale": linear.output_scale,
                            "rounding": "nearest_even",
                            "zero_fill_when_absent": not linear.has_bias,
                        },
                    }
                )
                maximum_k = max(maximum_k, linear.k)
                maximum_n = max(maximum_n, linear.n)
            _validate_l1_contract(maximum_k, maximum_weight_l1_bytes, maximum_n)

        artifacts = {
            "weights": {
                "file": weights_path.name,
                "size_bytes": weight_writer.offset,
                "sha256": weight_writer.sha256,
            },
            "parameters": {
                "file": parameters_path.name,
                "size_bytes": parameter_writer.offset,
                "sha256": parameter_writer.sha256,
            },
            "assembler_documents": {
                "file": documents_path.name,
                "size_bytes": documents_path.stat().st_size,
                "sha256": _sha256_file(documents_path),
                "encoding": "canonical_json_lines",
            },
            "commands": {
                "file": commands_path.name,
                "size_bytes": command_writer.offset,
                "sha256": command_writer.sha256,
                "format": npu_assembler.COMMAND_FORMAT,
            },
        }
        manifest_sha = _sha256_json(plan.manifest)
        output: dict[str, Any] = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "tool_version": TOOL_VERSION,
            "source": {
                "awq_manifest_format": plan.manifest["format"],
                "awq_manifest_sha256": manifest_sha,
                "calibration_format": plan.calibration["format"],
                "calibration_sha256": plan.calibration["calibration_sha256"],
                "lm_head_scale_correction": {
                    "format": LM_HEAD_SCALE_CORRECTION_FORMAT,
                    "applied": correction is not None,
                    "sha256": correction_sha256,
                    "codes_and_zero_points_unchanged": True,
                },
            },
            "scope": {
                "implemented": (
                    "all_awq_linear_projections_and_w4a8_lm_head"
                    if include_lm_head else "all_awq_linear_projections"
                ),
                "complete_transformer_graph": False,
                "first_token_validated": False,
            },
            "execution_contract": {
                "runtime_model": "awq_int4_w4a8",
                "dense_fp32_usage": "offline_calibration_only",
                "activation_transfer_owner": "npu_dma",
                "activation_reuse": "one_dma_per_linear_across_n_segments",
                "bias_prefill_owner": "npu_dma",
                "bulk_weight_transfer_owner": "npu_dma",
                "mqr1_staging_owner": "npu_dma",
                "matrix_accumulation": "int32_c_prefill_then_accumulate_c",
                "cpu_tensor_copy_operations": 0,
                "numeric_fallback_operations": 0,
                "segment_ordering": "submit_in_manifest_order",
                "inter_segment_barrier": "wait_for_segment_completion_before_next_submit",
            },
            "l1_layout": {
                "parameter_window": {
                    "base": PARAM_L1_BASE,
                    "limit": PARAM_L1_LIMIT,
                    "profile_slots": list(MQR3_PROFILE_SLOTS),
                },
                "activation": {"base": ACTIVATION_L1_BASE, "max_bytes": maximum_k},
                "weight": {
                    "base": WEIGHT_L1_BASE,
                    "max_bytes": maximum_weight_l1_bytes,
                    "dma_view_dtype": "int8",
                    "matrix_view_dtype": "int4",
                },
                "output_tile": {
                    "base": OUTPUT_L1_BASE,
                    "bytes": ((maximum_n + 15) // 16) * 64,
                    "tile_stride_bytes": 64,
                },
            },
            "coverage": {
                "layer_count": len({linear.layer for linear in plan.linears}),
                "linear_count": len(linears_output),
                "lm_head_linear_count": int(include_lm_head),
                "linear_with_bias_count": sum(linear.has_bias for linear in plan.linears),
                "segment_count": len(segments_output),
                "matrix_command_count": total_operations.get("direct_gemm", 0),
                "operation_count": sum(total_operations.values()),
                "operation_counts": dict(sorted(total_operations.items())),
            },
            "artifacts": artifacts,
            "linears": linears_output,
            "segments": segments_output,
        }
        output["composition_sha256"] = _sha256_json(output)
        (staging / "composition.json").write_text(
            _canonical_json(output, indent=2) + "\n", encoding="utf-8"
        )
        if destination.exists():
            backup = destination.with_name(destination.name + ".previous")
            if backup.exists():
                if backup.is_dir():
                    shutil.rmtree(backup)
                else:
                    backup.unlink()
            os.replace(destination, backup)
            try:
                os.replace(staging, destination)
            except BaseException:
                os.replace(backup, destination)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(staging, destination)
        return output
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--awq-manifest", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--include-lm-head",
        action="store_true",
        help="offline-quantize the dense tied LM Head into native W4A8",
    )
    parser.add_argument(
        "--lm-head-output-dtype", choices=("int8", "int16"), default="int16",
        help="native LM Head logit codes; INT16 preserves the calibrated range with a finer step",
    )
    parser.add_argument(
        "--lm-head-scale-correction",
        type=Path,
        help=(
            "optional NPZ of output-aware per-vocabulary LM Head scale "
            "multipliers; W4 codes and zero points remain unchanged"
        ),
    )
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help="replace an existing completed composition after staging succeeds",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        result = compose_model(
            arguments.checkpoint,
            arguments.awq_manifest,
            arguments.calibration,
            arguments.output_dir,
            include_lm_head=arguments.include_lm_head,
            lm_head_scale_correction=arguments.lm_head_scale_correction,
            lm_head_output_dtype=arguments.lm_head_output_dtype,
            replace_existing=arguments.replace_existing,
        )
    except Qwen25AwqCompositionError as error:
        print(f"qwen25_awq_compositor: {error}", file=sys.stderr)
        return 2
    coverage = result["coverage"]
    print(
        "QWEN25_AWQ_COMPOSITION_PASS "
        f"linears={coverage['linear_count']} "
        f"segments={coverage['segment_count']} "
        f"matrix_commands={coverage['matrix_command_count']} "
        f"sha256={result['composition_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CompositionArtifactReader",
    "FORMAT",
    "LinearPlan",
    "ModelCompositionPlan",
    "Qwen25AwqCompositionError",
    "compose_model",
    "plan_model_composition",
    "verify_composition_hash",
]
