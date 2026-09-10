#!/usr/bin/env python3
"""Build the formal Qwen2.5 position-specialized full-token command graph.

The first milestone emitted by this module is deliberately structural.  It
contains every one of the 24 transformer blocks, final RMSNorm, the real AWQ
LM-head composition and streaming NPU Argmax, but remains fail-closed until
the per-layer nonlinear parameter image has passed numerical validation.
Captured activations and host tensor arithmetic are never accepted.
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

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_vertical_slice as vertical
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api


FORMAT = "transformer_npu.qwen25_static_full_token_structure.v1"
QWEN25_LINEAR_COUNT = vertical.QWEN25_LAYERS * 7 + 1
ARGMAX_RESULT_L1 = 0x17FC0
LM_HEAD_WINDOW_L1 = vertical.Q_PROJ_OUTPUT_L1
FINAL_NORM_GAMMA_L1 = vertical.NORM_GAMMA_L1
FINAL_NORM_PARAMS_L1 = vertical.NORM_PARAMS_L1
FINAL_NORM_OUTPUT_L1 = vertical.Q_PROJ_INPUT_L1


class Qwen25StaticFullTokenError(ValueError):
    """The composition cannot form an auditable full-token structure."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25StaticFullTokenError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise Qwen25StaticFullTokenError(f"{path} must contain an object")
    return value


def _expected_linear_names() -> list[str]:
    names: list[str] = []
    for layer in range(vertical.QWEN25_LAYERS):
        root = f"model.layers.{layer}"
        names.extend(
            [
                f"{root}.self_attn.q_proj",
                f"{root}.self_attn.k_proj",
                f"{root}.self_attn.v_proj",
                f"{root}.self_attn.o_proj",
                f"{root}.mlp.gate_proj",
                f"{root}.mlp.up_proj",
                f"{root}.mlp.down_proj",
            ]
        )
    names.append("lm_head")
    return names


def load_composition_documents(
    composition_dir: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Load and authenticate every JSONL assembler document in composition."""

    composition = _read_json(composition_dir / "composition.json")
    linears = composition.get("linears")
    segments = composition.get("segments")
    if not isinstance(linears, list) or not isinstance(segments, list):
        raise Qwen25StaticFullTokenError("composition has no Linear/segment arrays")
    expected = _expected_linear_names()
    actual = [item.get("name") if isinstance(item, Mapping) else None for item in linears]
    if actual != expected:
        raise Qwen25StaticFullTokenError(
            "composition Linear order is not the Qwen2.5 24-layer contract"
        )
    loaded: list[tuple[dict[str, Any], dict[str, Any]]] = []
    next_column = [0] * len(linears)
    for index, raw_segment in enumerate(segments):
        if not isinstance(raw_segment, dict):
            raise Qwen25StaticFullTokenError(f"segments[{index}] must be an object")
        linear_index = int(raw_segment.get("linear_index", -1))
        if linear_index < 0 or linear_index >= len(linears):
            raise Qwen25StaticFullTokenError(f"segments[{index}] has invalid linear_index")
        columns = raw_segment.get("columns")
        if (
            not isinstance(columns, list)
            or len(columns) != 2
            or int(columns[0]) != next_column[linear_index]
            or int(columns[1]) <= int(columns[0])
        ):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] does not continue its Linear column range"
            )
        next_column[linear_index] = int(columns[1])
        record = raw_segment.get("assembler_document")
        if not isinstance(record, Mapping):
            raise Qwen25StaticFullTokenError(f"segments[{index}] has no assembler document")
        path = composition_dir / str(record.get("file", ""))
        try:
            with path.open("rb") as source:
                source.seek(int(record["offset"]))
                payload = source.read(int(record["size_bytes"]))
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise Qwen25StaticFullTokenError(
                f"cannot read segments[{index}] assembler document: {error}"
            ) from error
        if _sha256(payload.rstrip(b"\n")) != str(record.get("sha256", "")):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] assembler document SHA-256 mismatch"
            )
        document = json.loads(payload)
        if not isinstance(document, dict):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] assembler document is not an object"
            )
        loaded.append((raw_segment, document))
    for index, linear in enumerate(linears):
        if next_column[index] != int(linear.get("n", -1)):
            raise Qwen25StaticFullTokenError(
                f"Linear {linear.get('name')} segment coverage is incomplete"
            )
    return composition, loaded


def _segments_by_linear(
    composition: Mapping[str, Any],
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> list[list[tuple[dict[str, Any], dict[str, Any]]]]:
    result: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [
        [] for _ in composition["linears"]
    ]
    for segment, document in loaded:
        result[int(segment["linear_index"])].append((segment, document))
    return result


def _rename_first_activation(
    document: Mapping[str, Any], expected_name: str | None
) -> dict[str, Any]:
    result = copy.deepcopy(dict(document))
    operations = result.get("operations")
    if not isinstance(operations, list) or not operations:
        raise Qwen25StaticFullTokenError("Linear segment has no operations")
    if expected_name is not None:
        old_name = str(operations[0].get("name", ""))
        operations[0]["name"] = expected_name
        for operation in operations[1:]:
            dependencies = operation.get("depends_on")
            if isinstance(dependencies, list):
                operation["depends_on"] = [
                    expected_name if value == old_name else value
                    for value in dependencies
                ]
    return result


def _layer_projection_inputs(
    grouped: Sequence[Sequence[tuple[dict[str, Any], dict[str, Any]]]],
    layer: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = layer * 7
    expected_counts = (1, 1, 1, 1, 4, 4, 3)
    rows = [grouped[base + offset] for offset in range(7)]
    if tuple(len(row) for row in rows) != expected_counts:
        raise Qwen25StaticFullTokenError(
            f"layer {layer} composition segment shape is not 1/1/1/1/4/4/3"
        )
    flat = [item for row in rows for item in row]
    activation_names = (
        "l0_q_proj_c0_896.activation_dma",
        "l0_k_proj_c0_128.activation_dma",
        "l0_v_proj_c0_128.activation_dma",
        "l0_o_proj_c0_896.activation_dma",
        "l0_gate_proj_c0_1344.activation_dma",
        None,
        None,
        None,
        "l0_up_proj_c0_1344.activation_dma",
        None,
        None,
        None,
        "l0_down_proj_c0_416.activation_dma",
        None,
        None,
    )
    # The wire AREF carries a 24-bit offset.  This structural artifact keeps
    # the exact segment identity while recording offsets within its future
    # weight/parameter window; executable production will insert the audited
    # SET_WEIGHT_WINDOW schedule and pack the parameter windows.
    segments = []
    for segment, _document in flat:
        relocated = copy.deepcopy(segment)
        for key in ("weight_image", "parameter_image"):
            relocated[key]["offset"] = 0
        segments.append(relocated)
    documents = [
        _rename_first_activation(document, activation_name)
        for (_segment, document), activation_name in zip(
            flat, activation_names, strict=True
        )
    ]
    return segments, documents


def _namespace_layer_document(
    document: Mapping[str, Any], layer: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_tensors = copy.deepcopy(dict(document["tensors"]))
    tensor_names = {name: f"layer{layer}_{name}" for name in source_tensors}
    tensors = {
        tensor_names[name]: vertical._rewrite_tensor_references(tensor, tensor_names)
        for name, tensor in source_tensors.items()
    }
    source_operations = copy.deepcopy(list(document["operations"]))
    if layer:
        source_operations = [
            operation
            for operation in source_operations
            if operation.get("name") != "full.embedding.gather"
        ]
    operation_names: dict[str, str] = {}
    for operation in source_operations:
        old_name = str(operation["name"])
        if old_name.startswith("full.layer0."):
            new_name = old_name.replace("full.layer0.", f"full.layer{layer}.", 1)
        elif old_name == "full.embedding.gather":
            new_name = old_name
        else:
            new_name = f"full.layer{layer}.composition.{old_name}"
        operation_names[old_name] = new_name
    operations: list[dict[str, Any]] = []
    for operation in source_operations:
        old_name = str(operation["name"])
        operation["name"] = operation_names[old_name]
        operation["fields"] = vertical._rewrite_tensor_references(
            operation["fields"], tensor_names
        )
        operation.pop("depends_on", None)
        operation["flags"] = {"ordered": True}
        operation.pop("command_id", None)
        if (
            layer
            and old_name.startswith("full.layer0.input_norm.")
            and operation.get("opcode") == "NORM"
        ):
            source = operation["fields"]["common"]["src0"]
            source["addr"] = vertical.LAYER0_OUTPUT_L1 + (
                int(source["addr"]) - vertical.EMBEDDING_L1
            )
        if layer and old_name.startswith("full.layer0.attention.residual."):
            source = operation["fields"]["common"]["src0"]
            source["addr"] = vertical.LAYER0_OUTPUT_L1 + (
                int(source["addr"]) - vertical.EMBEDDING_L1
            )
        operations.append(operation)
    return tensors, operations


def _append_ordered(
    operations: list[dict[str, Any]],
    name: str,
    engine: str,
    opcode: str,
    fields: dict[str, Any],
) -> None:
    operations.append(
        {
            "name": name,
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
            "flags": {"ordered": True},
        }
    )


def build_structural_document(
    composition: Mapping[str, Any],
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    calibration: Mapping[str, Any],
    *,
    position: int = 0,
    kv_capacity: int = 1129,
) -> dict[str, Any]:
    """Build the complete topology while keeping unvalidated scales fail-closed."""

    if position != 0:
        raise Qwen25StaticFullTokenError(
            "first structural milestone supports position zero only"
        )
    actual_names = [
        item.get("name") if isinstance(item, Mapping) else None
        for item in composition.get("linears", [])
    ]
    if actual_names != _expected_linear_names():
        raise Qwen25StaticFullTokenError(
            "composition Linear order is not the Qwen2.5 24-layer contract"
        )
    attention_scales: list[dict[str, float]] = []
    try:
        for layer in range(vertical.QWEN25_LAYERS):
            attention_scales.append(
                calibration_api.attention_static_scales(calibration, layer)
            )
    except calibration_api.Qwen25CalibrationError as error:
        raise Qwen25StaticFullTokenError(
            f"static attention calibration is incomplete: {error}"
        ) from error
    grouped = _segments_by_linear(composition, loaded)
    if len(grouped) != QWEN25_LINEAR_COUNT:
        raise Qwen25StaticFullTokenError("composition must contain 169 Linears")
    tensors: dict[str, Any] = {}
    operations: list[dict[str, Any]] = []
    for layer in range(vertical.QWEN25_LAYERS):
        segments, documents = _layer_projection_inputs(grouped, layer)
        layer_document = vertical.build_document(
            documents[0],
            documents[1],
            documents[2],
            documents[3],
            ffn_projections=documents[4:],
            projection_segments=segments,
            constants_parameter_bytes=layer * 0x10000,
            ffn_parameter_offset=layer * 0x10000 + 0x4000,
            position=0,
            kv_capacity=kv_capacity,
        )
        layer_tensors, layer_operations = _namespace_layer_document(
            layer_document, layer
        )
        collisions = set(tensors) & set(layer_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"layer {layer} tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(layer_tensors)
        operations.extend(layer_operations)

    tensors.update(
        {
            "full_final_norm_gamma_ddr": {
                "addr": 0x180000,
                "space": "ddr",
                "base_select": "work",
                "dtype": "int8",
            },
            "full_final_norm_gamma_l1": {
                "addr": FINAL_NORM_GAMMA_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "full_final_norm_params_l1": {
                "addr": FINAL_NORM_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
            },
            "full_final_norm_output_l1": {
                "addr": FINAL_NORM_OUTPUT_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "full_argmax_result_l1": {
                "addr": ARGMAX_RESULT_L1,
                "space": "l1",
                "dtype": "int32",
            },
        }
    )
    _append_ordered(
        operations,
        "full.final_norm.parameters",
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": "full_final_norm_gamma_ddr",
                "dst": "full_final_norm_gamma_l1",
            },
            "dma": {"shape": [vertical.QWEN25_HIDDEN + 64], "count": vertical.QWEN25_HIDDEN + 64},
        },
    )
    roles = ["reduce0_partial"] * 3 + ["reduce0_final"] + ["output_partial"] * 3 + ["output_final"]
    for phase, role in enumerate(roles):
        start = (phase % 4) * 256
        length = min(256, vertical.QWEN25_HIDDEN - start)
        _append_ordered(
            operations,
            f"full.final_norm.{phase}",
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {"addr": vertical.LAYER0_OUTPUT_L1 + start, "space": "l1", "dtype": "int8"},
                    "src1": {"addr": FINAL_NORM_GAMMA_L1 + start, "space": "l1", "dtype": "int8"},
                    "dst": {"addr": FINAL_NORM_OUTPUT_L1 + start, "space": "l1", "dtype": "int8"},
                    "quant_params": "full_final_norm_params_l1",
                },
                "complex": {"rows": 1, "length": length, "function": "rmsnorm", "slice_role": role},
            },
        )

    lm_head = grouped[-1]
    if not lm_head:
        raise Qwen25StaticFullTokenError("composition has no LM-head segments")
    vocabulary = int(composition["linears"][-1]["n"])
    for segment_index, (segment, source_document) in enumerate(lm_head):
        column_start, column_end = (int(value) for value in segment["columns"])
        document = copy.deepcopy(source_document)
        expected_dma = None
        if segment_index == 0:
            expected_dma = str(document["operations"][0]["name"])
        output_delta = (
            LM_HEAD_WINDOW_L1
            - vertical.Q_PROJ_OUTPUT_L1
            - (column_start // 16) * 64
        )
        segment_tensors, segment_operations, _removed = vertical._prepare_projection(
            document,
            prefix=f"lm{segment_index}_",
            expected_activation_dma=expected_dma,
            output_delta=output_delta,
            weight_offset=0,
            parameter_offset=0,
            activation_l1_addr=FINAL_NORM_OUTPUT_L1,
        )
        collisions = set(tensors) & set(segment_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"LM-head tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(segment_tensors)
        for operation in segment_operations:
            operation["name"] = f"full.lm_head.segment{segment_index}.{operation['name']}"
            operation.pop("depends_on", None)
            operation["flags"] = {"ordered": True}
            operation.pop("command_id", None)
            operations.append(operation)
        local_offset = 0
        while column_start + local_offset < column_end:
            length = min(256, column_end - column_start - local_offset)
            final = column_start + local_offset + length == vocabulary
            _append_ordered(
                operations,
                f"full.argmax.c{column_start + local_offset}",
                "complex",
                "ARGMAX",
                {
                    "common": {
                        "src0": {
                            "addr": LM_HEAD_WINDOW_L1 + (local_offset // 16) * 64,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": "full_argmax_result_l1",
                    },
                    "complex": {
                        "rows": 1,
                        "length": length,
                        "slice_role": "reduce0_final" if final else "reduce0_partial",
                        "matrix_tiled_c": True,
                    },
                },
            )
            local_offset += length

    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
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
            "format": FORMAT,
            "position": position,
            "model_layers": vertical.QWEN25_LAYERS,
            "composition_linear_count": len(composition["linears"]),
            "composition_segment_count": len(loaded),
            "whole_token_executable": False,
            "structural_compile_only": True,
            "activation_replay": False,
            "oracle_activation_input": False,
            "runtime_cpu_tensor_math": False,
            "runtime_cpu_float_math": False,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "fail_closed_at": "layer_1_input_rmsnorm_static_parameters",
            "next_validation": "layer_1_attention_and_mlp_numeric_calibration",
            "runtime_dynamic_scale": False,
            "attention_static_scales": attention_scales,
            "window_schedule_executable": False,
            "lm_head_streaming_argmax": True,
            "argmax_result_l1": ARGMAX_RESULT_L1,
            "real_npu_structure": {
                "composition_matrix_segments": len(loaded),
                "transformer_layers": vertical.QWEN25_LAYERS,
                "final_norm": True,
                "lm_head_segments": len(lm_head),
                "streaming_argmax_slices": sum(
                    operation["opcode"] == "ARGMAX"
                    for operation in operations
                ),
            },
            "unresolved_executable_bindings": [
                "layer_1_through_layer_23_nonlinear_parameter_records",
                "final_norm_parameter_record",
                "weight_and_parameter_window_repack_schedule",
                "per_layer_rope_and_kv_index_constant_records",
            ],
        },
    }


def produce(
    composition_dir: Path, calibration_path: Path, output_dir: Path
) -> dict[str, Any]:
    composition, loaded = load_composition_documents(composition_dir)
    calibration = _read_json(calibration_path)
    document = build_structural_document(composition, loaded, calibration)
    compiled, command_image = npu_assembler.compile_document(document)
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "document": ("full-token.structure.npuasm.json", (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()),
        "commands": ("full-token.structure.cmd128.bin", command_image),
    }
    artifacts: dict[str, Any] = {}
    for name, (filename, payload) in payloads.items():
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, output_dir / filename)
        artifacts[name] = {"file": filename, "bytes": len(payload), "sha256": _sha256(payload)}
    manifest = {
        "format": FORMAT,
        "whole_token_executable": False,
        "structural_compile_only": True,
        "activation_replay": False,
        "runtime_cpu_tensor_math": False,
        "runtime_cpu_float_math": False,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "fail_closed_at": document["metadata"]["fail_closed_at"],
        "command_count": len(compiled),
        "model_layers": vertical.QWEN25_LAYERS,
        "composition_linear_count": len(composition["linears"]),
        "composition_segment_count": len(loaded),
        "runtime_dynamic_scale": False,
        "calibration_sha256": calibration.get("calibration_sha256"),
        "artifacts": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            produce(args.composition, args.calibration, args.output),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
