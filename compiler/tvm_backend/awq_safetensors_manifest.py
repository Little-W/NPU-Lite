#!/usr/bin/env python3
"""Inspect an AWQ safetensors checkpoint without materializing model tensors.

The static NPU exporter needs a complete, auditable inventory before it can
pack a model into DDR images.  AWQ checkpoints are usually presented as a
collection of independently named safetensors rather than as Linear-layer
objects, which makes partial exports easy to mistake for a complete model.

This module provides the model-neutral boundary for that inventory.  It
accepts a single ``.safetensors`` file, a checkpoint directory, or a standard
``*.safetensors.index.json`` shard index.  It reads only safetensors metadata,
recognises AutoAWQ GEMM groups, validates their packed dimensions, and emits a
canonical JSON manifest.  The normal path deliberately contains no tensor
values and does not depend on PyTorch, Transformers, or a particular model
family.  An explicit tied-word-embedding verification mode streams raw
safetensors byte ranges through SHA-256 without materialising either tensor.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


MANIFEST_FORMAT = "transformer_npu.awq_safetensors_manifest.v1"
AWQ_BITS = 4
AWQ_WORD_BITS = 32
AWQ_VALUES_PER_WORD = AWQ_WORD_BITS // AWQ_BITS


class AwqSafetensorsManifestError(ValueError):
    """A checkpoint cannot be represented by the AWQ export planner."""


_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_DTYPE_ALIASES = {
    "BOOL": "BOOL",
    "INT8": "I8",
    "UINT8": "U8",
    "INT16": "I16",
    "UINT16": "U16",
    "INT32": "I32",
    "UINT32": "U32",
    "INT64": "I64",
    "UINT64": "U64",
    "FLOAT16": "F16",
    "HALF": "F16",
    "BFLOAT16": "BF16",
    "FLOAT32": "F32",
    "FLOAT": "F32",
    "FLOAT64": "F64",
    "DOUBLE": "F64",
}
_INTEGER_DTYPES = frozenset(("I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64"))
_FLOAT_DTYPES = frozenset(("F16", "BF16", "F32", "F64"))
_AWQ_COMPONENTS = frozenset(("qweight", "qzeros", "scales", "g_idx", "bias"))
_AWQ_REQUIRED_COMPONENTS = ("qweight", "qzeros", "scales")


@dataclasses.dataclass(frozen=True)
class TensorRecord:
    """One tensor's metadata, read from a safetensors header only."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    byte_count: int
    file: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "byte_count": self.byte_count,
            "dtype": self.dtype,
            "file": self.file,
            "name": self.name,
            "shape": list(self.shape),
        }

    @property
    def element_count(self) -> int:
        elements = 1
        for dimension in self.shape:
            elements *= dimension
        return elements


@dataclasses.dataclass(frozen=True)
class _CheckpointSource:
    """Resolved file set and optional Hugging Face shard index."""

    root: Path
    files: tuple[Path, ...]
    kind: str
    index_path: Path | None
    weight_map: Mapping[str, str] | None
    config_path: Path | None


def _error(message: str) -> AwqSafetensorsManifestError:
    return AwqSafetensorsManifestError(message)


def _normalise_dtype(value: Any, location: str) -> str:
    dtype = str(value).upper()
    dtype = _DTYPE_ALIASES.get(dtype, dtype)
    if dtype not in _DTYPE_BYTES:
        raise _error(f"{location} uses unsupported safetensors dtype {value!r}")
    return dtype


def _positive_shape(shape: Any, location: str) -> tuple[int, ...]:
    if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)):
        raise _error(f"{location} shape is not a sequence")
    dimensions: list[int] = []
    for index, value in enumerate(shape):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise _error(f"{location} shape[{index}] must be a positive integer")
        dimensions.append(value)
    return tuple(dimensions)


def _tensor_byte_count(shape: tuple[int, ...], dtype: str) -> int:
    elements = 1
    for dimension in shape:
        elements *= dimension
    return elements * _DTYPE_BYTES[dtype]


def _relative_file(root: Path, path: Path, location: str) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise _error(f"{location} lies outside checkpoint root") from error


def _resolve_inside_root(root: Path, raw: str, location: str) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise _error(f"{location} must be a relative checkpoint filename")
    resolved = (root / candidate).resolve()
    _relative_file(root, resolved, location)
    return resolved


def _read_json(path: Path, location: str) -> Mapping[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise _error(f"cannot read {location} {path}: {error}") from error
    if not isinstance(parsed, Mapping):
        raise _error(f"{location} must be a JSON object")
    return parsed


def _checkpoint_config(source: _CheckpointSource) -> Mapping[str, Any] | None:
    """Read optional model metadata once for all manifest-level contracts."""

    if source.config_path is None:
        return None
    return _read_json(source.config_path, "checkpoint config")


def _select_index(directory: Path) -> Path | None:
    preferred = directory / "model.safetensors.index.json"
    if preferred.is_file():
        return preferred.resolve()
    candidates = sorted(directory.glob("*.safetensors.index.json"))
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise _error(f"checkpoint has multiple safetensors shard indices: {names}")
    return candidates[0].resolve() if candidates else None


def _parse_index(index_path: Path) -> tuple[tuple[Path, ...], Mapping[str, str]]:
    root = index_path.parent.resolve()
    document = _read_json(index_path, "safetensors shard index")
    raw_weight_map = document.get("weight_map")
    if not isinstance(raw_weight_map, Mapping) or not raw_weight_map:
        raise _error("safetensors shard index requires a non-empty weight_map")
    weight_map: dict[str, str] = {}
    files: set[Path] = set()
    for tensor_name, raw_filename in raw_weight_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise _error("safetensors shard index has an invalid tensor name")
        if not isinstance(raw_filename, str) or not raw_filename:
            raise _error(f"safetensors shard index {tensor_name!r} has an invalid filename")
        shard = _resolve_inside_root(root, raw_filename, f"weight_map[{tensor_name!r}]")
        if shard.suffix != ".safetensors" or not shard.is_file():
            raise _error(f"weight_map[{tensor_name!r}] references missing safetensors shard")
        weight_map[tensor_name] = _relative_file(root, shard, "indexed safetensors shard")
        files.add(shard)
    return tuple(sorted(files, key=lambda path: _relative_file(root, path, "shard"))), weight_map


def _resolve_checkpoint_source(checkpoint: str | Path) -> _CheckpointSource:
    path = Path(checkpoint).expanduser().resolve()
    if path.is_file() and path.suffix == ".safetensors":
        root = path.parent.resolve()
        return _CheckpointSource(
            root=root,
            files=(path,),
            kind="single_file",
            index_path=None,
            weight_map=None,
            config_path=(root / "config.json").resolve() if (root / "config.json").is_file() else None,
        )
    if path.is_file() and path.name.endswith(".safetensors.index.json"):
        files, weight_map = _parse_index(path)
        root = path.parent.resolve()
        return _CheckpointSource(
            root=root,
            files=files,
            kind="indexed_shards",
            index_path=path,
            weight_map=weight_map,
            config_path=(root / "config.json").resolve() if (root / "config.json").is_file() else None,
        )
    if not path.is_dir():
        raise _error("checkpoint must be a .safetensors file, index JSON, or directory")
    index_path = _select_index(path)
    root = path.resolve()
    if index_path is not None:
        files, weight_map = _parse_index(index_path)
        return _CheckpointSource(
            root=root,
            files=files,
            kind="indexed_shards",
            index_path=index_path,
            weight_map=weight_map,
            config_path=(root / "config.json").resolve() if (root / "config.json").is_file() else None,
        )
    files = tuple(sorted(root.glob("*.safetensors"), key=lambda item: item.name))
    if not files:
        raise _error("checkpoint directory contains no .safetensors files")
    return _CheckpointSource(
        root=root,
        files=tuple(path.resolve() for path in files),
        kind="single_file" if len(files) == 1 else "unindexed_shards",
        index_path=None,
        weight_map=None,
        config_path=(root / "config.json").resolve() if (root / "config.json").is_file() else None,
    )


def _safe_open() -> Any:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise _error(
            "safetensors is required to inspect an AWQ checkpoint; install safetensors"
        ) from error
    return safe_open


def _scan_tensor_records(source: _CheckpointSource) -> tuple[TensorRecord, ...]:
    safe_open = _safe_open()
    records: dict[str, TensorRecord] = {}
    for file_path in source.files:
        relative = _relative_file(source.root, file_path, "safetensors shard")
        try:
            # 只读取 safetensors 元信息，不能为扫描形状而依赖 PyTorch。
            handle_context = safe_open(str(file_path), framework="np")
            with handle_context as handle:
                keys = sorted(str(key) for key in handle.keys())
                for name in keys:
                    if not name:
                        raise _error(f"{relative} contains an empty tensor name")
                    if name in records:
                        raise _error(f"tensor {name!r} appears in multiple safetensors shards")
                    try:
                        tensor_slice = handle.get_slice(name)
                        shape = _positive_shape(tensor_slice.get_shape(), f"tensor {name!r}")
                        dtype = _normalise_dtype(tensor_slice.get_dtype(), f"tensor {name!r}")
                    except AttributeError as error:
                        raise _error(
                            "installed safetensors lacks metadata-only get_slice support"
                        ) from error
                    records[name] = TensorRecord(
                        name=name,
                        dtype=dtype,
                        shape=shape,
                        byte_count=_tensor_byte_count(shape, dtype),
                        file=relative,
                    )
        except AwqSafetensorsManifestError:
            raise
        except Exception as error:
            raise _error(f"cannot inspect safetensors shard {relative}: {error}") from error

    if source.weight_map is not None:
        expected = set(source.weight_map)
        observed = set(records)
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            detail = []
            if missing:
                detail.append("missing " + ", ".join(missing[:3]))
            if extra:
                detail.append("unexpected " + ", ".join(extra[:3]))
            raise _error("safetensors shard index disagrees with shard contents: " + "; ".join(detail))
        for name, record in records.items():
            if source.weight_map[name] != record.file:
                raise _error(f"safetensors shard index assigns {name!r} to a different file")
    return tuple(records[name] for name in sorted(records))


def _positive_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _error(f"{location} must be a positive integer")
    return value


def _checkpoint_group_size(
    config: Mapping[str, Any] | None, requested_group_size: int | None
) -> tuple[int | None, str | None]:
    requested: int | None = None
    if requested_group_size is not None:
        requested = _positive_integer(requested_group_size, "requested AWQ group_size")
    declared: int | None = None
    if config is not None:
        raw_quantization = config.get("quantization_config")
        if raw_quantization is not None:
            if not isinstance(raw_quantization, Mapping):
                raise _error("config.quantization_config must be an object")
            raw_size = raw_quantization.get("group_size", raw_quantization.get("q_group_size"))
            if raw_size is not None:
                declared = _positive_integer(raw_size, "config AWQ group_size")
            raw_bits = raw_quantization.get("bits")
            if raw_bits is not None and raw_bits != AWQ_BITS:
                raise _error("config quantization bits must be 4 for an AWQ checkpoint")
    if requested is not None and declared is not None and requested != declared:
        raise _error("requested AWQ group_size disagrees with checkpoint config")
    if requested is not None:
        return requested, "argument"
    if declared is not None:
        return declared, "config.quantization_config.group_size"
    return None, None


def _tie_word_embeddings(config: Mapping[str, Any] | None) -> bool | None:
    """Return the explicit checkpoint tie declaration, if any."""

    if config is None or "tie_word_embeddings" not in config:
        return None
    value = config["tie_word_embeddings"]
    if not isinstance(value, bool):
        raise _error("config.tie_word_embeddings must be a boolean")
    return value


def _expect_rank(record: TensorRecord, rank: int, role: str) -> None:
    if len(record.shape) != rank:
        raise _error(f"AWQ {role} tensor {record.name!r} must have rank {rank}")


def _binding(record: TensorRecord | None) -> dict[str, Any] | None:
    return None if record is None else record.as_dict()


def _group_size_for_linear(
    *,
    name: str,
    k: int,
    group_count: int,
    declared_group_size: int | None,
    declared_group_size_source: str | None,
) -> tuple[int, str]:
    if declared_group_size is not None:
        if (k + declared_group_size - 1) // declared_group_size != group_count:
            raise _error(
                f"AWQ Linear {name!r} has K={k}, group_count={group_count}, which "
                f"does not match group_size={declared_group_size}"
            )
        assert declared_group_size_source is not None
        return declared_group_size, declared_group_size_source
    if k % group_count:
        raise _error(
            f"AWQ Linear {name!r} has ambiguous group_size: K={k} is not divisible "
            f"by group_count={group_count}; provide --group-size or config.json"
        )
    return k // group_count, "inferred_exact_k_div_group_count"


def _build_quantized_linears(
    records: Mapping[str, TensorRecord],
    declared_group_size: int | None,
    declared_group_size_source: str | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    components: dict[str, dict[str, TensorRecord]] = defaultdict(dict)
    for record in records.values():
        if "." not in record.name:
            continue
        base, suffix = record.name.rsplit(".", 1)
        if suffix in _AWQ_COMPONENTS:
            components[base][suffix] = record

    linears: list[dict[str, Any]] = []
    consumed: set[str] = set()
    for name in sorted(components):
        group = components[name]
        awq_signals = set(group) & set(_AWQ_REQUIRED_COMPONENTS + ("g_idx",))
        if not awq_signals:
            continue
        missing = [component for component in _AWQ_REQUIRED_COMPONENTS if component not in group]
        if missing:
            raise _error(
                f"AWQ tensor group {name!r} is incomplete; missing " + ", ".join(missing)
            )
        qweight = group["qweight"]
        qzeros = group["qzeros"]
        scales = group["scales"]
        _expect_rank(qweight, 2, "qweight")
        _expect_rank(qzeros, 2, "qzeros")
        _expect_rank(scales, 2, "scales")
        if qweight.dtype not in ("I32", "U32"):
            raise _error(f"AWQ qweight tensor {qweight.name!r} must use I32 or U32 packing")
        if qzeros.dtype not in ("I32", "U32"):
            raise _error(f"AWQ qzeros tensor {qzeros.name!r} must use I32 or U32 packing")
        if scales.dtype not in _FLOAT_DTYPES:
            raise _error(f"AWQ scales tensor {scales.name!r} must use a floating dtype")
        k, packed_n = qweight.shape
        group_count, qzeros_packed_n = qzeros.shape
        if packed_n != qzeros_packed_n:
            raise _error(f"AWQ Linear {name!r} qweight and qzeros packed-N dimensions differ")
        n = packed_n * AWQ_VALUES_PER_WORD
        if scales.shape != (group_count, n):
            raise _error(
                f"AWQ Linear {name!r} scales shape {list(scales.shape)} must equal "
                f"[group_count={group_count}, N={n}]"
            )
        group_size, group_size_source = _group_size_for_linear(
            name=name,
            k=k,
            group_count=group_count,
            declared_group_size=declared_group_size,
            declared_group_size_source=declared_group_size_source,
        )
        g_idx = group.get("g_idx")
        if g_idx is not None:
            _expect_rank(g_idx, 1, "g_idx")
            if g_idx.shape != (k,) or g_idx.dtype not in _INTEGER_DTYPES:
                raise _error(
                    f"AWQ g_idx tensor {g_idx.name!r} must be an integer vector of length K={k}"
                )
        bias = group.get("bias")
        if bias is not None:
            _expect_rank(bias, 1, "bias")
            if bias.shape != (n,) or bias.dtype not in _FLOAT_DTYPES:
                raise _error(
                    f"AWQ bias tensor {bias.name!r} must be a floating vector of length N={n}"
                )
        component_bytes = {
            component: group[component].byte_count
            for component in ("qweight", "qzeros", "scales", "g_idx", "bias")
            if component in group
        }
        bindings = {
            component: _binding(group.get(component))
            for component in ("qweight", "qzeros", "scales", "g_idx", "bias")
        }
        linears.append(
            {
                "component_bytes": component_bytes,
                "group_shape": {
                    "count": group_count,
                    "last_group_k": k - (group_count - 1) * group_size,
                    "size": group_size,
                    "size_source": group_size_source,
                },
                "has_bias": bias is not None,
                "has_g_idx": g_idx is not None,
                "logical_shape": {"k": k, "n": n},
                "name": name,
                "packing": {
                    "bits": AWQ_BITS,
                    "layout": "awq_gemm_k_by_n_over_8",
                    "values_per_word": AWQ_VALUES_PER_WORD,
                    "word_bits": AWQ_WORD_BITS,
                },
                "parameter_bytes": sum(component_bytes.values()),
                "tensors": bindings,
            }
        )
        consumed.update(record.name for record in group.values())
    if not linears:
        raise _error("checkpoint contains no complete AWQ qweight/qzeros/scales groups")
    return linears, consumed


def _retained_role(name: str) -> str:
    lowered = name.lower()
    if "embed" in lowered or "tok_embeddings" in lowered or ".wte." in lowered:
        return "embedding"
    if "lm_head" in lowered:
        return "lm_head"
    if "norm" in lowered:
        return "norm"
    if lowered.endswith(".bias"):
        return "bias"
    return "other"


def _sum_by_key(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for item in items:
        name = str(item[key])
        totals[name] = totals.get(name, 0) + int(item["byte_count"])
    return {name: totals[name] for name in sorted(totals)}


def _count_by_key(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    totals: dict[str, int] = {}
    for item in items:
        name = str(item[key])
        totals[name] = totals.get(name, 0) + 1
    return {name: totals[name] for name in sorted(totals)}


def _read_safetensors_header(path: Path) -> tuple[Mapping[str, Any], int, int]:
    """Return raw safetensors header and data-region bounds without tensors."""

    try:
        file_bytes = path.stat().st_size
        with path.open("rb") as stream:
            encoded_length = stream.read(8)
            if len(encoded_length) != 8:
                raise _error(f"safetensors shard {path.name} lacks an 8-byte header length")
            header_bytes = struct.unpack("<Q", encoded_length)[0]
            if header_bytes > file_bytes - 8:
                raise _error(f"safetensors shard {path.name} header exceeds file length")
            encoded_header = stream.read(header_bytes)
    except AwqSafetensorsManifestError:
        raise
    except OSError as error:
        raise _error(f"cannot read safetensors shard header {path}: {error}") from error
    if len(encoded_header) != header_bytes:
        raise _error(f"safetensors shard {path.name} has a truncated header")
    try:
        parsed = json.loads(encoded_header)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _error(f"safetensors shard {path.name} header is not JSON") from error
    if not isinstance(parsed, Mapping):
        raise _error(f"safetensors shard {path.name} header must be an object")
    return parsed, 8 + header_bytes, file_bytes


def _raw_tensor_span(
    source: _CheckpointSource, record: TensorRecord
) -> tuple[Path, int, int]:
    """Locate one raw tensor byte range and recheck its header identity."""

    files = {
        _relative_file(source.root, path, "safetensors shard"): path
        for path in source.files
    }
    path = files.get(record.file)
    if path is None:
        raise _error(f"tensor {record.name!r} has no source safetensors shard")
    header, data_start, file_bytes = _read_safetensors_header(path)
    entry = header.get(record.name)
    if not isinstance(entry, Mapping):
        raise _error(f"safetensors header lacks tensor {record.name!r}")
    shape = _positive_shape(entry.get("shape"), f"tensor {record.name!r}")
    dtype = _normalise_dtype(entry.get("dtype"), f"tensor {record.name!r}")
    if shape != record.shape or dtype != record.dtype:
        raise _error(f"safetensors raw header changed identity for tensor {record.name!r}")
    raw_offsets = entry.get("data_offsets")
    if (
        not isinstance(raw_offsets, Sequence)
        or isinstance(raw_offsets, (str, bytes))
        or len(raw_offsets) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in raw_offsets)
    ):
        raise _error(f"tensor {record.name!r} has invalid safetensors data_offsets")
    start, end = int(raw_offsets[0]), int(raw_offsets[1])
    if start < 0 or end < start or end - start != record.byte_count:
        raise _error(f"tensor {record.name!r} raw byte range does not match metadata")
    if data_start + end > file_bytes:
        raise _error(f"tensor {record.name!r} raw byte range exceeds its shard")
    return path, data_start + start, end - start


def _stream_raw_sha256(path: Path, offset: int, byte_count: int) -> str:
    """Hash one safetensors tensor in bounded chunks without tensor allocation."""

    digest = hashlib.sha256()
    remaining = byte_count
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            while remaining:
                block = stream.read(min(remaining, 1 << 20))
                if not block:
                    raise _error(f"safetensors shard {path.name} ended during raw hash")
                digest.update(block)
                remaining -= len(block)
    except AwqSafetensorsManifestError:
        raise
    except OSError as error:
        raise _error(f"cannot stream safetensors shard {path}: {error}") from error
    return digest.hexdigest()


def _word_embedding_candidates(
    records: Mapping[str, TensorRecord], suffix: str
) -> list[TensorRecord]:
    return [
        records[name]
        for name in sorted(records)
        if name == suffix or name.endswith("." + suffix)
    ]


def _tied_word_embedding_contract(
    source: _CheckpointSource,
    records: Mapping[str, TensorRecord],
    config: Mapping[str, Any] | None,
    *,
    verify_tied_weights: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build candidates and only return aliases proven safe for DDR sharing."""

    declared = _tie_word_embeddings(config)
    contract: dict[str, Any] = {
        "config_tie_word_embeddings": declared,
        "verification_requested": verify_tied_weights,
        "candidates": [],
    }
    if declared is not True:
        return contract, []

    embeddings = _word_embedding_candidates(records, "embed_tokens.weight")
    lm_heads = _word_embedding_candidates(records, "lm_head.weight")
    if len(embeddings) != 1 or len(lm_heads) != 1:
        contract["candidates"].append(
            {
                "alias_tensor_candidates": [record.name for record in lm_heads],
                "canonical_tensor_candidates": [record.name for record in embeddings],
                "config_tie_word_embeddings": True,
                "verification": {
                    "mode": "not_attempted",
                    "status": "no_unique_embed_tokens_lm_head_pair",
                },
            }
        )
        return contract, []

    canonical = embeddings[0]
    alias = lm_heads[0]
    shape_dtype_match = canonical.shape == alias.shape and canonical.dtype == alias.dtype
    candidate: dict[str, Any] = {
        "alias_applied": False,
        "alias_tensor": alias.name,
        "alias_tensor_bytes": alias.byte_count,
        "canonical_tensor": canonical.name,
        "canonical_tensor_bytes": canonical.byte_count,
        "config_tie_word_embeddings": True,
        "logical_parameter_savings_if_verified": alias.element_count if shape_dtype_match else 0,
        "shape_dtype_match": shape_dtype_match,
        "static_ddr_savings_bytes_if_verified": alias.byte_count if shape_dtype_match else 0,
    }
    if not shape_dtype_match:
        candidate["verification"] = {
            "mode": "not_attempted",
            "status": "rejected_shape_or_dtype_mismatch",
        }
        contract["candidates"].append(candidate)
        return contract, []
    if not verify_tied_weights:
        candidate["verification"] = {
            "mode": "metadata_only",
            "status": "candidate_unverified",
        }
        contract["candidates"].append(candidate)
        return contract, []

    canonical_path, canonical_offset, canonical_bytes = _raw_tensor_span(source, canonical)
    alias_path, alias_offset, alias_bytes = _raw_tensor_span(source, alias)
    canonical_hash = _stream_raw_sha256(canonical_path, canonical_offset, canonical_bytes)
    alias_hash = _stream_raw_sha256(alias_path, alias_offset, alias_bytes)
    candidate["verification"] = {
        "alias_sha256": alias_hash,
        "canonical_sha256": canonical_hash,
        "mode": "streaming_raw_sha256",
        "status": "verified_equal" if canonical_hash == alias_hash else "verified_not_equal",
    }
    contract["candidates"].append(candidate)
    if canonical_hash != alias_hash:
        return contract, []
    candidate["alias_applied"] = True
    return contract, [
        {
            "alias_tensor": alias.name,
            "canonical_tensor": canonical.name,
            "logical_parameter_savings": alias.element_count,
            "static_ddr_savings_bytes": alias.byte_count,
        }
    ]


def scan_awq_safetensors_checkpoint(
    checkpoint: str | Path,
    *,
    group_size: int | None = None,
    verify_tied_weights: bool = False,
) -> dict[str, Any]:
    """Return a deterministic AWQ checkpoint export manifest.

    ``group_size`` is optional when the checkpoint's ``config.json`` provides
    it, or when every Linear permits exact ``K / group_count`` inference.  It
    is required for a non-divisible K dimension without a checkpoint config.
    ``verify_tied_weights`` is opt-in: it streams only candidate embedding and
    LM-head raw byte ranges to establish a safe static-DDR alias.
    """

    if not isinstance(verify_tied_weights, bool):
        raise _error("verify_tied_weights must be a boolean")
    source = _resolve_checkpoint_source(checkpoint)
    tensor_records = _scan_tensor_records(source)
    records = {record.name: record for record in tensor_records}
    config = _checkpoint_config(source)
    declared_group_size, declared_group_size_source = _checkpoint_group_size(
        config, group_size
    )
    linears, consumed = _build_quantized_linears(
        records, declared_group_size, declared_group_size_source
    )

    retained_records = [record for record in tensor_records if record.name not in consumed]
    retained: list[dict[str, Any]] = []
    for record in retained_records:
        item = record.as_dict()
        item["role"] = _retained_role(record.name)
        retained.append(item)

    component_totals = {
        component: sum(
            int(linear["component_bytes"].get(component, 0)) for linear in linears
        )
        for component in ("qweight", "qzeros", "scales", "g_idx", "bias")
    }
    quantized_bytes = sum(component_totals.values())
    retained_bytes = sum(int(item["byte_count"]) for item in retained)
    total_bytes = sum(record.byte_count for record in tensor_records)
    total_count = len(tensor_records)
    retained_role_bytes = _sum_by_key(retained, "role")
    retained_role_count = _count_by_key(retained, "role")
    retained_dtype_bytes = _sum_by_key(retained, "dtype")
    retained_dtype_count = _count_by_key(retained, "dtype")
    quantized_tensor_count = sum(
        sum(1 for value in linear["tensors"].values() if value is not None)
        for linear in linears
    )
    source_files = [
        {
            "byte_count": path.stat().st_size,
            "file": _relative_file(source.root, path, "safetensors shard"),
        }
        for path in source.files
    ]
    source_files.sort(key=lambda item: str(item["file"]))
    checkpoint_file_bytes = sum(int(item["byte_count"]) for item in source_files)
    if checkpoint_file_bytes < total_bytes:
        raise AssertionError("safetensors files are smaller than their tensor payloads")
    tied_word_embeddings, safe_aliases = _tied_word_embedding_contract(
        source,
        records,
        config,
        verify_tied_weights=verify_tied_weights,
    )
    safe_alias_bytes = sum(int(item["static_ddr_savings_bytes"]) for item in safe_aliases)
    safe_alias_parameters = sum(
        int(item["logical_parameter_savings"]) for item in safe_aliases
    )
    logical_quantized_weight_count = sum(
        int(linear["logical_shape"]["k"]) * int(linear["logical_shape"]["n"])
        for linear in linears
    )
    logical_quantized_bias_count = sum(
        int(linear["logical_shape"]["n"])
        for linear in linears
        if bool(linear["has_bias"])
    )
    logical_retained_parameter_count = sum(record.element_count for record in retained_records)
    logical_unaliased_parameter_count = (
        logical_quantized_weight_count
        + logical_quantized_bias_count
        + logical_retained_parameter_count
    )
    static_ddr_unique_bytes = total_bytes - safe_alias_bytes
    logical_unique_parameter_count = (
        logical_unaliased_parameter_count - safe_alias_parameters
    )
    source_manifest: dict[str, Any] = {
        "checkpoint_kind": source.kind,
        "files": source_files,
        "metadata_only": not verify_tied_weights,
        "raw_tensor_content_verification": (
            "streaming_sha256" if verify_tied_weights else "none"
        ),
    }
    if source.index_path is not None:
        source_manifest["index_file"] = _relative_file(
            source.root, source.index_path, "safetensors shard index"
        )
    if source.config_path is not None:
        source_manifest["config_file"] = _relative_file(
            source.root, source.config_path, "checkpoint config"
        )

    manifest = {
        "coverage": {
            "accounted_tensor_bytes": quantized_bytes + retained_bytes,
            "accounted_tensor_count": quantized_tensor_count + len(retained),
            "quantized_bytes_by_component": component_totals,
            "quantized_linear_count": len(linears),
            "quantized_linear_parameter_bytes": quantized_bytes,
            "quantized_linear_tensor_count": quantized_tensor_count,
            "quantized_linear_with_bias_count": sum(
                int(linear["has_bias"]) for linear in linears
            ),
            "quantized_linear_with_g_idx_count": sum(
                int(linear["has_g_idx"]) for linear in linears
            ),
            "retained_bytes_by_dtype": retained_dtype_bytes,
            "retained_bytes_by_role": retained_role_bytes,
            "retained_fp16_bytes": sum(
                int(item["byte_count"]) for item in retained if item["dtype"] == "F16"
            ),
            "retained_fp16_tensor_count": sum(
                int(item["dtype"] == "F16") for item in retained
            ),
            "retained_tensor_bytes": retained_bytes,
            "retained_tensor_count": len(retained),
            "retained_tensors_by_dtype": retained_dtype_count,
            "retained_tensors_by_role": retained_role_count,
            "total_tensor_bytes": total_bytes,
            "total_tensor_count": total_count,
        },
        "export_planning": {
            "linear_source": "quantized_linears",
            "preserved_tensor_source": "retained_tensors",
            "required_next_inputs": [
                "activation_calibration",
                "output_quantization",
                "ddr_layout_policy",
                "static_decode_schedule",
            ],
            "tensor_values_materialized": False,
        },
        "format": MANIFEST_FORMAT,
        "quantization": {
            "bits": AWQ_BITS,
            "declared_group_size": declared_group_size,
            "declared_group_size_source": declared_group_size_source,
            "packing": "awq_gemm",
            "values_per_word": AWQ_VALUES_PER_WORD,
            "word_bits": AWQ_WORD_BITS,
        },
        "quantized_linears": linears,
        "retained_tensors": retained,
        "schema_version": 1,
        "source": source_manifest,
        "storage_accounting": {
            "checkpoint_physical": {
                "definition": (
                    "safetensors shard files, including their headers and excluding "
                    "config/index JSON metadata"
                ),
                "safetensors_container_overhead_bytes": checkpoint_file_bytes - total_bytes,
                "safetensors_file_bytes": checkpoint_file_bytes,
                "stored_tensor_element_count": sum(
                    record.element_count for record in tensor_records
                ),
                "tensor_payload_bytes": total_bytes,
            },
            "logical_parameters": {
                "definition": (
                    "unpacked AWQ qweight values plus Linear bias values and "
                    "preserved tensor elements; qzeros/scales/g_idx are "
                    "quantization metadata and excluded"
                ),
                "logical_parameter_count": logical_unique_parameter_count,
                "quantized_bias_parameter_count": logical_quantized_bias_count,
                "quantized_weight_parameter_count": logical_quantized_weight_count,
                "retained_parameter_count": logical_retained_parameter_count,
                "safe_alias_parameter_savings": safe_alias_parameters,
                "unaliased_parameter_count": logical_unaliased_parameter_count,
            },
            "static_ddr": {
                "safe_alias_savings_bytes": safe_alias_bytes,
                "safe_aliases": safe_aliases,
                "unaliased_tensor_bytes": total_bytes,
                "unaliased_tensor_count": total_count,
                "unique_tensor_bytes": static_ddr_unique_bytes,
                "unique_tensor_count": total_count - len(safe_aliases),
            },
            "tied_word_embeddings": tied_word_embeddings,
        },
    }
    if manifest["coverage"]["accounted_tensor_bytes"] != total_bytes:
        raise AssertionError("AWQ manifest lost tensor byte accounting")
    if manifest["coverage"]["accounted_tensor_count"] != total_count:
        raise AssertionError("AWQ manifest lost tensor count accounting")
    return manifest


def render_awq_safetensors_manifest(manifest: Mapping[str, Any]) -> str:
    """Encode one manifest canonically for reproducible export planning."""

    return json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def write_awq_safetensors_manifest(
    checkpoint: str | Path,
    output: str | Path,
    *,
    group_size: int | None = None,
    verify_tied_weights: bool = False,
) -> dict[str, Any]:
    """Scan ``checkpoint`` and atomically write its canonical JSON manifest."""

    manifest = scan_awq_safetensors_checkpoint(
        checkpoint,
        group_size=group_size,
        verify_tied_weights=verify_tied_weights,
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = render_awq_safetensors_manifest(manifest)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=destination.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            temporary.write(encoded)
        Path(temporary_name).replace(destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return manifest


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="AWQ .safetensors file, shard index, or checkpoint directory",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--group-size",
        type=int,
        help="override/configuration when checkpoint metadata cannot prove group size",
    )
    parser.add_argument(
        "--verify-tied-weights",
        action="store_true",
        help=(
            "stream SHA-256 over tied embed_tokens/lm_head raw safetensors "
            "ranges before allowing a static-DDR alias"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        manifest = write_awq_safetensors_manifest(
            arguments.checkpoint,
            arguments.output,
            group_size=arguments.group_size,
            verify_tied_weights=arguments.verify_tied_weights,
        )
    except AwqSafetensorsManifestError as error:
        print(f"awq_safetensors_manifest: {error}")
        return 2
    coverage = manifest["coverage"]
    storage = manifest["storage_accounting"]
    print(
        "AWQ_SAFETENSORS_MANIFEST_PASS "
        f"linears={coverage['quantized_linear_count']} "
        f"retained={coverage['retained_tensor_count']} "
        f"tensor_bytes={coverage['total_tensor_bytes']} "
        f"checkpoint_physical_bytes={storage['checkpoint_physical']['safetensors_file_bytes']} "
        f"logical_parameters={storage['logical_parameters']['logical_parameter_count']} "
        f"static_ddr_alias_savings_bytes={storage['static_ddr']['safe_alias_savings_bytes']} "
        f"static_ddr_unique_bytes={storage['static_ddr']['unique_tensor_bytes']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AWQ_BITS",
    "AWQ_VALUES_PER_WORD",
    "MANIFEST_FORMAT",
    "AwqSafetensorsManifestError",
    "render_awq_safetensors_manifest",
    "scan_awq_safetensors_checkpoint",
    "write_awq_safetensors_manifest",
]
