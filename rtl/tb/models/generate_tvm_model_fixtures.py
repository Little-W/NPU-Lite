#!/usr/bin/env python3
"""Emit small TVM Relax model partitions for RTL end-to-end tests.

Each fixture starts from a fixed-shape Relax graph that contains one real
accelerator partition.  TVM partitions the constant-weight MatMul into the
``transformer_npu`` external function and keeps the integer bias add on the
host.  The model-specific host stages are recorded separately because an RTL
testbench only executes the NPU partition.  The files consumed by the RTL
testbench are taken from the artifact written by the TVM codegen callback,
rather than reconstructed from an independent command generator.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
COMPILER = ROOT / "compiler"
for candidate in (COMPILER, COMPILER / "tvm_backend", COMPILER / "traditional"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import model_artifacts  # noqa: E402
import npu_assembler  # noqa: E402
import tvm_relax_backend  # noqa: E402

import tvm  # noqa: E402
from tvm import relax  # noqa: E402
from tvm.relax.backend.contrib.transformer_npu import (  # noqa: E402
    partition_for_transformer_npu,
    set_artifact_callback,
)


SYSTEM_MEMORY_BYTES = 2 << 20
ARRAY_ROWS = 16
ARRAY_COLS = 16
CPU_REFERENCE_MAGIC = b"TVMCPU01"
CPU_REFERENCE_HEADER = struct.Struct("<8s8I")
CPU_MODEL_IDS = {
    "transformer": 1,
    "rnn": 2,
    "gru": 3,
    "lstm": 4,
    "cnn": 5,
}
DIRECT_MODEL_NAME = "direct_gemm"
DIRECT_ROWS = 64
DIRECT_INNER = 511
DIRECT_COLUMNS = 64
DIRECT_SEED = 0x44495245


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """One fixed-shape NPU partition and the model steps outside this test."""

    name: str
    input_shape: tuple[int, int]
    output_columns: int
    steps: int
    hidden: int
    seed: int
    model_context_steps: tuple[str, ...]
    description: str

    @property
    def inner(self) -> int:
        return self.input_shape[1]

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.input_shape[0], self.output_columns)


SPECS = (
    ModelSpec(
        name="transformer",
        input_shape=(3, 4),
        output_columns=12,
        steps=3,
        hidden=4,
        seed=0x4E505501,
        model_context_steps=(
            "attention score",
            "softmax",
            "attention value",
        ),
        description=(
            "three-token QKV projection; CPU/DPI then performs scaled "
            "attention, Softmax and an output projection"
        ),
    ),
    ModelSpec(
        name="rnn",
        input_shape=(4, 3),
        output_columns=4,
        steps=4,
        hidden=4,
        seed=0x4E505502,
        model_context_steps=("tanh", "hidden-state update"),
        description=(
            "four-step input affine term; CPU/DPI performs recurrent affine "
            "work, Tanh and hidden-state update"
        ),
    ),
    ModelSpec(
        name="gru",
        input_shape=(4, 3),
        output_columns=12,
        steps=4,
        hidden=4,
        seed=0x4E505503,
        model_context_steps=(
            "update-gate sigmoid",
            "reset-gate sigmoid",
            "candidate tanh",
            "hidden-state update",
        ),
        description=(
            "four-step three-gate input affine term; CPU/DPI performs "
            "recurrent gates and hidden-state update"
        ),
    ),
    ModelSpec(
        name="lstm",
        input_shape=(4, 3),
        output_columns=16,
        steps=4,
        hidden=4,
        seed=0x4E505504,
        model_context_steps=(
            "input-gate sigmoid",
            "forget-gate sigmoid",
            "cell-candidate tanh",
            "output-gate sigmoid",
            "cell and hidden-state update",
        ),
        description=(
            "four-step four-gate input affine term; CPU/DPI performs "
            "cell-state and hidden-state update"
        ),
    ),
    ModelSpec(
        name="cnn",
        input_shape=(4, 4),
        output_columns=2,
        steps=2,
        hidden=2,
        seed=0x4E505505,
        model_context_steps=("2x2 patch extraction", "ReLU"),
        description=(
            "im2col-style matrix multiplication for four 2x2 patches and "
            "two output channels; CPU/DPI checks direct Conv2D and ReLU"
        ),
    ),
)


def fnv1a64(values: bytes) -> str:
    value = 0xCBF29CE484222325
    for item in values:
        value ^= item
        value = (value * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{value:016x}"


def write_hex(path: Path, values: bytes) -> None:
    path.write_text(
        "".join(f"{value:02x}\n" for value in values),
        encoding="ascii",
    )


def write_commands(path: Path, image: bytes) -> list[int]:
    if len(image) % 16:
        raise RuntimeError("TVM instruction image is not 128-bit aligned")
    commands = [
        int.from_bytes(image[offset : offset + 16], "little")
        for offset in range(0, len(image), 16)
    ]
    path.write_text(
        "".join(f"{command:032x}\n" for command in commands),
        encoding="ascii",
    )
    return commands


def _round_to_i32(values: np.ndarray) -> np.ndarray:
    """Use the same half-away-from-zero rule as C llround."""

    rounded = np.where(
        values >= 0.0,
        np.floor(values + 0.5),
        np.ceil(values - 0.5),
    )
    return np.clip(
        rounded,
        np.iinfo(np.int32).min,
        np.iinfo(np.int32).max,
    ).astype("<i4")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _make_cnn_im2col(image: np.ndarray) -> np.ndarray:
    """Arrange four 2x2 patches from a 3x3 image as four matrix rows."""

    result = np.empty((4, 4), dtype=np.int8)
    row = 0
    for y in range(2):
        for x in range(2):
            result[row] = image[y : y + 2, x : x + 2].reshape(-1)
            row += 1
    return result


def _make_input_and_weight(
    spec: ModelSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if spec.name == "cnn":
        raw_image = rng.integers(-3, 4, size=(3, 3), dtype=np.int8)
        return (
            _make_cnn_im2col(raw_image),
            rng.integers(
                -3,
                4,
                size=(spec.inner, spec.output_columns),
                dtype=np.int8,
            ),
            raw_image,
        )
    return (
        rng.integers(-3, 4, size=spec.input_shape, dtype=np.int8),
        rng.integers(
            -3,
            4,
            size=(spec.inner, spec.output_columns),
            dtype=np.int8,
        ),
        None,
    )


def _build_cpu_reference(
    spec: ModelSpec,
    rng: np.random.Generator,
    partition_result: np.ndarray,
    host_bias: np.ndarray,
    raw_image: np.ndarray | None,
    weight_values: np.ndarray,
) -> tuple[np.ndarray, bytes, dict[str, int]]:
    """Build the CPU/DPI continuation and its independently checked output."""

    steps = spec.steps
    hidden = spec.hidden
    values = partition_result.astype(np.float64) + host_bias.astype(np.float64)
    if spec.name == "transformer":
        output_weight = rng.integers(-3, 4, size=(hidden, hidden), dtype=np.int32)
        output_bias = rng.integers(-8, 9, size=(hidden,), dtype=np.int32)
        qkv = values.reshape(steps, 3, hidden) / 16.0
        query = qkv[:, 0, :]
        key = qkv[:, 1, :]
        value = qkv[:, 2, :]
        scores = (query @ key.T) / math.sqrt(float(hidden))
        scores -= np.max(scores, axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        context = probabilities @ value
        final_values = (context @ output_weight.astype(np.float64)) / 4.0
        final_values += output_bias.astype(np.float64)
        payload = np.concatenate(
            (host_bias, output_weight.reshape(-1), output_bias)
        )
        final = _round_to_i32(final_values * 256.0).reshape(-1)
    elif spec.name == "rnn":
        recurrent = rng.integers(-2, 3, size=(hidden, hidden), dtype=np.int32)
        previous = np.zeros((hidden,), dtype=np.float64)
        states = np.empty((steps, hidden), dtype=np.float64)
        for step in range(steps):
            preactivation = values[step] + previous @ recurrent
            previous = np.tanh(preactivation / 16.0)
            states[step] = previous
        payload = np.concatenate((host_bias, recurrent.reshape(-1)))
        final = _round_to_i32(states * 256.0).reshape(-1)
    elif spec.name == "gru":
        recurrent = rng.integers(
            -2,
            3,
            size=(3, hidden, hidden),
            dtype=np.int32,
        )
        previous = np.zeros((hidden,), dtype=np.float64)
        states = np.empty((steps, hidden), dtype=np.float64)
        for step in range(steps):
            update = _sigmoid(
                (values[step, :hidden] + previous @ recurrent[0]) / 16.0
            )
            reset = _sigmoid(
                (values[step, hidden : 2 * hidden] + previous @ recurrent[1])
                / 16.0
            )
            candidate = np.tanh(
                (
                    values[step, 2 * hidden : 3 * hidden]
                    + (reset * previous) @ recurrent[2]
                )
                / 16.0
            )
            previous = (1.0 - update) * candidate + update * previous
            states[step] = previous
        payload = np.concatenate((host_bias, recurrent.reshape(-1)))
        final = _round_to_i32(states * 256.0).reshape(-1)
    elif spec.name == "lstm":
        recurrent = rng.integers(
            -2,
            3,
            size=(4, hidden, hidden),
            dtype=np.int32,
        )
        previous_hidden = np.zeros((hidden,), dtype=np.float64)
        previous_cell = np.zeros((hidden,), dtype=np.float64)
        states = np.empty((steps, 2, hidden), dtype=np.float64)
        for step in range(steps):
            gate = []
            for gate_index in range(4):
                start = gate_index * hidden
                gate.append(
                    values[step, start : start + hidden]
                    + previous_hidden @ recurrent[gate_index]
                )
            input_gate = _sigmoid(gate[0] / 16.0)
            forget_gate = _sigmoid(gate[1] / 16.0)
            cell_candidate = np.tanh(gate[2] / 16.0)
            output_gate = _sigmoid(gate[3] / 16.0)
            previous_cell = forget_gate * previous_cell + input_gate * cell_candidate
            previous_hidden = output_gate * np.tanh(previous_cell)
            states[step, 0] = previous_hidden
            states[step, 1] = previous_cell
        payload = np.concatenate((host_bias, recurrent.reshape(-1)))
        final = _round_to_i32(states * 256.0).reshape(-1)
    elif spec.name == "cnn":
        if raw_image is None:
            raise RuntimeError("CNN fixture requires its original image")
        output_channels = spec.output_columns
        raw = np.empty((4, output_channels), dtype=np.int32)
        row = 0
        for y in range(2):
            for x in range(2):
                patch = raw_image[y : y + 2, x : x + 2].astype(np.int32)
                raw[row] = patch.reshape(-1) @ weight_values.astype(np.int32)
                row += 1
        if not np.array_equal(raw, partition_result):
            raise RuntimeError("CNN im2col data does not match direct convolution")
        final = np.maximum(raw + host_bias, 0).astype("<i4").reshape(-1)
        payload = np.concatenate(
            (host_bias, raw_image.astype(np.int32).reshape(-1), weight_values.reshape(-1))
        )
    else:
        raise ValueError(f"unsupported model: {spec.name}")
    payload_i32 = np.asarray(payload, dtype="<i4")
    header = CPU_REFERENCE_HEADER.pack(
        CPU_REFERENCE_MAGIC,
        CPU_MODEL_IDS[spec.name],
        steps,
        hidden,
        spec.input_shape[0],
        spec.output_columns,
        int(final.size),
        int(payload_i32.size),
        0,
    )
    return final.astype("<i4"), header + payload_i32.tobytes(), {
        "cpu_reference_model_id": CPU_MODEL_IDS[spec.name],
        "cpu_reference_payload_i32": int(payload_i32.size),
    }


def _selector_region_name(selector: int) -> str:
    for name, code in npu_assembler.GADDR_BASE_CODES.items():
        if int(code) == selector:
            return name
    raise RuntimeError(f"unknown global-address selector {selector}")


def _tensor_address(
    runtime: dict,
    offsets: dict[str, int],
    binding: dict,
) -> int:
    region = _selector_region_name(int(binding["base_select"]))
    return offsets[region] + int(binding["region_offset"])


def _build_module(
    spec: ModelSpec,
    weight_values: np.ndarray,
    host_bias: np.ndarray,
):
    """Build a full Relax graph whose MatMul is the NPU partition."""

    builder = relax.BlockBuilder()
    input_tensor = relax.Var(
        "accelerator_input",
        relax.TensorStructInfo(spec.input_shape, "int8"),
    )
    weight = relax.const(weight_values)
    bias = relax.const(host_bias)
    with builder.function("main", [input_tensor]):
        with builder.dataflow():
            projected = builder.emit(
                relax.op.matmul(input_tensor, weight, out_dtype="int32")
            )
            host_result = builder.emit(relax.op.add(projected, bias))
            output = builder.emit_output(host_result)
        builder.emit_func_output(output)
    return builder.get()


def _build_direct_module(weight_values: np.ndarray):
    """Build a standalone MatMul selected for the Direct Array."""

    builder = relax.BlockBuilder()
    input_tensor = relax.Var(
        "accelerator_input",
        relax.TensorStructInfo((DIRECT_ROWS, DIRECT_INNER), "int8"),
    )
    weight = relax.const(weight_values)
    with builder.function("main", [input_tensor]):
        with builder.dataflow():
            output = builder.emit(
                relax.op.matmul(input_tensor, weight, out_dtype="int32")
            )
            output = builder.emit_output(output)
        builder.emit_func_output(output)
    return builder.get()


def _compile_relax_artifact(
    spec: ModelSpec,
    output_dir: Path,
    module,
    *,
    direct_array_enable: bool = False,
) -> tuple[dict, dict, str, str]:
    artifact_dir = output_dir / "tvm_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict] = []
    descriptions: list[dict] = []
    base_callback = tvm_relax_backend.make_artifact_callback(
        artifact_dir=artifact_dir,
        emit_raw=True,
        embed_artifacts=False,
    )

    def callback(description, options):
        descriptions.append(dict(description))
        artifact = base_callback(description, options)
        artifacts.append(artifact)
        return artifact

    previous_callback = set_artifact_callback(callback)
    try:
        partitioned = partition_for_transformer_npu(module)
        lowered = relax.transform.RunCodegen(
            {
                "transformer_npu": {
                    "array_rows": ARRAY_ROWS,
                    "array_cols": ARRAY_COLS,
                    "direct_array_enable": int(direct_array_enable),
                }
            }
        )(partitioned)
    finally:
        set_artifact_callback(previous_callback)
    if len(artifacts) != 1 or len(descriptions) != 1:
        raise RuntimeError(
            f"{spec.name}: expected one TVM external MatMul, got "
            f"{len(artifacts)}"
        )
    operations = descriptions[0].get("nodes", [])
    if [item.get("op") for item in operations] != ["relax.matmul"]:
        raise RuntimeError(f"{spec.name}: TVM did not isolate the MatMul")
    return artifacts[0], descriptions[0], str(partitioned), str(lowered)


def _pack_direct_a(values: np.ndarray) -> bytes:
    """Pack row-major INT8 A[64,511] for the Direct Array L1 port."""

    if values.shape != (DIRECT_ROWS, DIRECT_INNER) or values.dtype != np.int8:
        raise RuntimeError("Direct A shape or dtype is invalid")
    groups = (DIRECT_INNER + 3) // 4
    packed = bytearray((DIRECT_ROWS // 16) * groups * 128)
    for tile_row in range(DIRECT_ROWS // 16):
        tile_base = tile_row * groups * 128
        for group in range(groups):
            for row in range(16):
                source_row = tile_row * 16 + row
                for lane in range(4):
                    source_k = group * 4 + lane
                    if source_k < DIRECT_INNER:
                        packed[tile_base + group * 128 + row * 8 + lane] = (
                            int(values[source_row, source_k]) & 0xFF
                        )
    return bytes(packed)


def _pack_direct_c(values: np.ndarray) -> bytes:
    """Pack row-major INT32 C[64,64] in the Direct Array store order."""

    if values.shape != (DIRECT_ROWS, DIRECT_COLUMNS) or values.dtype != np.dtype("<i4"):
        raise RuntimeError("Direct C shape or dtype is invalid")
    packed = bytearray((DIRECT_ROWS // 16) * (DIRECT_COLUMNS // 16) * 1024)
    value_bytes = values.tobytes()
    for tile_row in range(DIRECT_ROWS // 16):
        for tile_column in range(DIRECT_COLUMNS // 16):
            tile_base = (tile_row * (DIRECT_COLUMNS // 16) + tile_column) * 1024
            for row in range(16):
                for column in range(16):
                    source_offset = (
                        ((tile_row * 16 + row) * DIRECT_COLUMNS + tile_column * 16 + column)
                        * 4
                    )
                    destination_offset = (
                        tile_base + (column // 2) * 128 + row * 8 + (column % 2) * 4
                    )
                    packed[destination_offset : destination_offset + 4] = (
                        value_bytes[source_offset : source_offset + 4]
                    )
    return bytes(packed)


def _operation_counts(runtime: dict) -> dict[str, int]:
    return {
        engine: sum(
            1
            for item in runtime["operations"]
            if item["engine"] == engine
        )
        for engine in ("dma", "matrix", "vector", "complex", "control")
    }


def build_fixture(root: Path, spec: ModelSpec) -> dict:
    output_dir = root / spec.name
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    input_values, weight_values, raw_image = _make_input_and_weight(spec, rng)
    host_bias = rng.integers(
        -31,
        32,
        size=(spec.output_columns,),
        dtype=np.int32,
    )
    module = _build_module(spec, weight_values, host_bias)
    artifact, description, partitioned_text, lowered_text = _compile_relax_artifact(
        spec,
        output_dir,
        module,
    )
    artifact_key = str(artifact["artifact_key"])
    artifact_dir = output_dir / "tvm_artifacts"
    runtime = json.loads(
        (artifact_dir / f"{artifact_key}.runtime.json").read_text(
            encoding="utf-8"
        )
    )
    command_image = (artifact_dir / f"{artifact_key}.cmd.bin").read_bytes()
    weight_image = (artifact_dir / f"{artifact_key}.const.bin").read_bytes()
    expected_partition = (
        input_values.astype(np.int32) @ weight_values.astype(np.int32)
    ).astype("<i4")
    expected_add = (expected_partition + host_bias).astype("<i4")
    expected_final, cpu_reference, cpu_reference_info = _build_cpu_reference(
        spec,
        rng,
        expected_partition,
        host_bias,
        raw_image,
        weight_values,
    )
    input_bytes = input_values.view(np.uint8).tobytes()
    output_bytes = expected_partition.tobytes()
    add_bytes = expected_add.tobytes()
    final_bytes = expected_final.tobytes()

    regions, offsets, total_bytes = model_artifacts._region_layout(
        type("Result", (), {"runtime": runtime})()
    )
    del regions
    if total_bytes > SYSTEM_MEMORY_BYTES:
        raise RuntimeError(f"{spec.name}: fixture exceeds system memory")
    if len(runtime["inputs"]) != 1 or len(runtime["outputs"]) != 1:
        raise RuntimeError(f"{spec.name}: expected one NPU input and output")
    input_binding = runtime["inputs"][0]
    output_binding = runtime["outputs"][0]
    input_ddr = _tensor_address(runtime, offsets, input_binding)
    output_ddr = _tensor_address(runtime, offsets, output_binding)
    constant_region = _selector_region_name(int(runtime["constant_base_select"]))
    weight_ddr = offsets[constant_region] + int(
        runtime["constant_region_offset"]
    )

    commands = write_commands(output_dir / "commands.hex", command_image)
    write_hex(output_dir / "weights.hex", weight_image)
    write_hex(
        output_dir / "reference_weight.hex",
        weight_values.view(np.uint8).tobytes(),
    )
    write_hex(output_dir / "reference_bias.hex", host_bias.tobytes())
    write_hex(output_dir / "input.hex", input_bytes)
    write_hex(output_dir / "expected_partition.hex", output_bytes)
    write_hex(output_dir / "expected_add.hex", add_bytes)
    write_hex(output_dir / "expected_final.hex", final_bytes)
    (output_dir / "cpu_reference.bin").write_bytes(cpu_reference)
    batches = runtime["batches"]
    (output_dir / "batches.hex").write_text(
        "".join(f"{len(batch):02x}\n" for batch in batches),
        encoding="ascii",
    )
    (output_dir / "partitioned_relax.txt").write_text(
        partitioned_text + "\n",
        encoding="utf-8",
    )
    (output_dir / "lowered_relax.txt").write_text(
        lowered_text + "\n",
        encoding="utf-8",
    )

    operations = _operation_counts(runtime)
    matrix_nodes = [
        item for item in runtime["operations"] if item["engine"] == "matrix"
    ]
    if not matrix_nodes:
        raise RuntimeError(f"{spec.name}: generated command image has no Matrix task")
    manifest = {
        "format_version": 1,
        "model": spec.name,
        "description": spec.description,
        "source": "TVM Relax",
        "codegen": "relax.ext.transformer_npu",
        "artifact_key": artifact_key,
        "relax_description_sha256": hashlib.sha256(
            json.dumps(description, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "accelerated_partition": ["relax.matmul"],
        "tvm_relax_cpu_operations": ["relax.add"],
        "cpu_dpi_continuation_operations": list(spec.model_context_steps),
        "input_shape": list(spec.input_shape),
        "weight_shape": [spec.inner, spec.output_columns],
        "output_shape": list(spec.output_shape),
        "matrix_rows": spec.input_shape[0],
        "matrix_inner": spec.inner,
        "matrix_cols": spec.output_columns,
        "input_dtype": "int8",
        "weight_dtype": "int8",
        "output_dtype": "int32",
        "command_bits": 128,
        "command_count": len(commands),
        "batch_count": len(batches),
        "command_ids": [((command >> 112) & 0x3FF) for command in commands],
        "commands_file": "commands.hex",
        "batches_file": "batches.hex",
        "weights_file": "weights.hex",
        "reference_weight_file": "reference_weight.hex",
        "reference_bias_file": "reference_bias.hex",
        "input_file": "input.hex",
        "expected_partition_file": "expected_partition.hex",
        "expected_add_file": "expected_add.hex",
        "cpu_reference_file": "cpu_reference.bin",
        "expected_final_file": "expected_final.hex",
        "commands_fnv1a64": fnv1a64(command_image),
        "weights_fnv1a64": fnv1a64(weight_image),
        "reference_weight_fnv1a64": fnv1a64(
            weight_values.view(np.uint8).tobytes()
        ),
        "reference_bias_fnv1a64": fnv1a64(host_bias.tobytes()),
        "input_fnv1a64": fnv1a64(input_bytes),
        "expected_partition_fnv1a64": fnv1a64(output_bytes),
        "expected_add_fnv1a64": fnv1a64(add_bytes),
        "cpu_reference_fnv1a64": fnv1a64(cpu_reference),
        "expected_final_fnv1a64": fnv1a64(final_bytes),
        "weight_bytes": len(weight_image),
        "reference_weight_bytes": weight_values.size,
        "reference_bias_bytes": host_bias.nbytes,
        "input_bytes": len(input_bytes),
        "output_bytes": len(output_bytes),
        "expected_add_bytes": len(add_bytes),
        "cpu_reference_bytes": len(cpu_reference),
        "final_output_bytes": len(final_bytes),
        "input_ddr": input_ddr,
        "weight_ddr": weight_ddr,
        "output_ddr": output_ddr,
        "input_base": offsets["input"],
        "weight_base": offsets["weight"],
        "work_base": offsets["work"],
        "work_bytes": int(runtime["ddr_regions"]["work"]["bytes"]),
        "output_base": offsets["output"],
        "output_region_bytes": int(runtime["ddr_regions"]["output"]["bytes"]),
        "kv_base": offsets["kv"],
        "kv_bytes": int(runtime["ddr_regions"]["kv"]["bytes"]),
        "m_axi_addr_base": 0,
        "m_axi_addr_limit": total_bytes - 8,
        "system_memory_bytes": SYSTEM_MEMORY_BYTES,
        "l1_bytes": int(runtime["l1_bytes"]),
        "l1_allocation_end": int(runtime["l1_allocation_end"]),
        "operation_counts": operations,
        "matrix_task_count": len(matrix_nodes),
        "physical_base_source": "generated_c_config",
        **cpu_reference_info,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_direct_fixture(root: Path) -> dict:
    """Emit a large standalone Direct Array fixture from a Relax MatMul."""

    output_dir = root / DIRECT_MODEL_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(DIRECT_SEED)
    input_values = rng.integers(
        -3, 4, size=(DIRECT_ROWS, DIRECT_INNER), dtype=np.int8
    )
    weight_values = rng.integers(
        -3, 4, size=(DIRECT_INNER, DIRECT_COLUMNS), dtype=np.int8
    )
    module = _build_direct_module(weight_values)
    direct_spec = ModelSpec(
        name=DIRECT_MODEL_NAME,
        input_shape=(DIRECT_ROWS, DIRECT_INNER),
        output_columns=DIRECT_COLUMNS,
        steps=0,
        hidden=0,
        seed=DIRECT_SEED,
        model_context_steps=(),
        description=(
            "64x511 by 511x64 INT8 MatMul compiled by TVM to one "
            "Direct Array task"
        ),
    )
    artifact, description, partitioned_text, lowered_text = _compile_relax_artifact(
        direct_spec,
        output_dir,
        module,
        direct_array_enable=True,
    )
    artifact_key = str(artifact["artifact_key"])
    artifact_dir = output_dir / "tvm_artifacts"
    runtime = json.loads(
        (artifact_dir / f"{artifact_key}.runtime.json").read_text(
            encoding="utf-8"
        )
    )
    command_image = (artifact_dir / f"{artifact_key}.cmd.bin").read_bytes()
    weight_image = (artifact_dir / f"{artifact_key}.const.bin").read_bytes()
    direct_panels = runtime.get("direct_panels")
    if not isinstance(direct_panels, list) or len(direct_panels) != 1:
        raise RuntimeError("Direct fixture does not contain one panel record")
    panel = direct_panels[0]
    if not isinstance(panel, dict):
        raise RuntimeError("Direct fixture panel record is invalid")
    if (
        panel.get("m") != DIRECT_ROWS
        or panel.get("n") != DIRECT_COLUMNS
        or panel.get("k") != DIRECT_INNER
        or panel.get("dtype") != "int8"
    ):
        raise RuntimeError("Direct fixture panel shape is invalid")

    expected_row_major = (
        input_values.astype(np.int32) @ weight_values.astype(np.int32)
    ).astype("<i4")
    input_bytes = input_values.tobytes()
    packed_a = _pack_direct_a(input_values)
    packed_c = _pack_direct_c(expected_row_major)
    if (
        len(packed_a) != int(panel["packed_a_bytes"])
        or len(packed_c) != int(panel["packed_c_bytes"])
    ):
        raise RuntimeError("Direct panel byte size differs from generated runtime")

    regions, offsets, total_bytes = model_artifacts._region_layout(
        type("Result", (), {"runtime": runtime})()
    )
    del regions
    if total_bytes > SYSTEM_MEMORY_BYTES:
        raise RuntimeError("Direct fixture exceeds system memory")
    if len(runtime["inputs"]) != 1 or len(runtime["outputs"]) != 1:
        raise RuntimeError("Direct fixture requires one input and one output")
    input_ddr = _tensor_address(runtime, offsets, runtime["inputs"][0])
    output_ddr = _tensor_address(runtime, offsets, runtime["outputs"][0])
    constant_region = _selector_region_name(int(runtime["constant_base_select"]))
    weight_ddr = offsets[constant_region] + int(runtime["constant_region_offset"])
    packed_a_region = _selector_region_name(int(panel["packed_a_base_select"]))
    packed_c_region = _selector_region_name(int(panel["packed_c_base_select"]))
    packed_a_ddr = offsets[packed_a_region] + int(panel["packed_a_region_offset"])
    packed_c_ddr = offsets[packed_c_region] + int(panel["packed_c_region_offset"])

    commands = write_commands(output_dir / "commands.hex", command_image)
    write_hex(output_dir / "weights.hex", weight_image)
    write_hex(output_dir / "reference_weight.hex", weight_values.tobytes())
    write_hex(output_dir / "reference_bias.hex", bytes(4))
    write_hex(output_dir / "input.hex", input_bytes)
    write_hex(output_dir / "packed_a.hex", packed_a)
    write_hex(output_dir / "expected_partition.hex", packed_c)
    write_hex(output_dir / "expected_add.hex", packed_c)
    write_hex(output_dir / "expected_final.hex", packed_c)
    (output_dir / "cpu_reference.bin").write_bytes(b"\x00")
    (output_dir / "batches.hex").write_text(
        "".join(f"{len(batch):02x}\n" for batch in runtime["batches"]),
        encoding="ascii",
    )
    (output_dir / "partitioned_relax.txt").write_text(
        partitioned_text + "\n", encoding="utf-8"
    )
    (output_dir / "lowered_relax.txt").write_text(
        lowered_text + "\n", encoding="utf-8"
    )

    operations = _operation_counts(runtime)
    matrix_nodes = [
        item for item in runtime["operations"] if item["engine"] == "matrix"
    ]
    if len(matrix_nodes) != 1 or matrix_nodes[0]["opcode"] != "DIRECT_GEMM":
        raise RuntimeError("Direct fixture did not generate one DIRECT_GEMM")
    manifest = {
        "format_version": 1,
        "model": DIRECT_MODEL_NAME,
        "description": direct_spec.description,
        "source": "TVM Relax",
        "codegen": "relax.ext.transformer_npu",
        "artifact_key": artifact_key,
        "relax_description_sha256": hashlib.sha256(
            json.dumps(description, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "accelerated_partition": ["relax.matmul"],
        "tvm_relax_cpu_operations": [],
        "cpu_dpi_continuation_operations": [],
        "direct_panel_output": True,
        "input_shape": [DIRECT_ROWS, DIRECT_INNER],
        "weight_shape": [DIRECT_INNER, DIRECT_COLUMNS],
        "output_shape": [DIRECT_ROWS, DIRECT_COLUMNS],
        "matrix_rows": DIRECT_ROWS,
        "matrix_inner": DIRECT_INNER,
        "matrix_cols": DIRECT_COLUMNS,
        "input_dtype": "int8",
        "weight_dtype": "int8",
        "output_dtype": "int32",
        "command_bits": 128,
        "command_count": len(commands),
        "batch_count": len(runtime["batches"]),
        "command_ids": [((command >> 112) & 0x3FF) for command in commands],
        "commands_file": "commands.hex",
        "batches_file": "batches.hex",
        "weights_file": "weights.hex",
        "reference_weight_file": "reference_weight.hex",
        "reference_bias_file": "reference_bias.hex",
        "input_file": "input.hex",
        "direct_packed_a_file": "packed_a.hex",
        "expected_partition_file": "expected_partition.hex",
        "expected_add_file": "expected_add.hex",
        "cpu_reference_file": "cpu_reference.bin",
        "expected_final_file": "expected_final.hex",
        "commands_fnv1a64": fnv1a64(command_image),
        "weights_fnv1a64": fnv1a64(weight_image),
        "reference_weight_fnv1a64": fnv1a64(weight_values.tobytes()),
        "reference_bias_fnv1a64": fnv1a64(bytes(4)),
        "input_fnv1a64": fnv1a64(input_bytes),
        "direct_packed_a_fnv1a64": fnv1a64(packed_a),
        "expected_partition_fnv1a64": fnv1a64(packed_c),
        "weight_bytes": len(weight_image),
        "reference_weight_bytes": weight_values.nbytes,
        "reference_bias_bytes": 4,
        "input_bytes": len(input_bytes),
        "output_bytes": len(packed_c),
        "expected_add_bytes": len(packed_c),
        "cpu_reference_bytes": 1,
        "final_output_bytes": len(packed_c),
        "input_ddr": input_ddr,
        "weight_ddr": weight_ddr,
        "output_ddr": output_ddr,
        "direct_packed_a_ddr": packed_a_ddr,
        "direct_packed_c_ddr": packed_c_ddr,
        "input_base": offsets["input"],
        "weight_base": offsets["weight"],
        "work_base": offsets["work"],
        "work_bytes": int(runtime["ddr_regions"]["work"]["bytes"]),
        "output_base": offsets["output"],
        "output_region_bytes": int(runtime["ddr_regions"]["output"]["bytes"]),
        "kv_base": offsets["kv"],
        "kv_bytes": int(runtime["ddr_regions"]["kv"]["bytes"]),
        "m_axi_addr_base": 0,
        "m_axi_addr_limit": total_bytes - 8,
        "system_memory_bytes": SYSTEM_MEMORY_BYTES,
        "l1_bytes": int(runtime["l1_bytes"]),
        "l1_allocation_end": int(runtime["l1_allocation_end"]),
        "operation_counts": operations,
        "matrix_task_count": len(matrix_nodes),
        "physical_base_source": "generated_c_config",
        "cpu_reference_model_id": 0,
        "cpu_reference_payload_i32": 0,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def selected_specs(names: Iterable[str]) -> tuple[ModelSpec, ...]:
    requested = tuple(names)
    by_name = {spec.name: spec for spec in SPECS}
    if not requested:
        return SPECS
    unknown = sorted(set(requested) - (set(by_name) | {DIRECT_MODEL_NAME}))
    if unknown:
        raise ValueError("unknown model(s): " + ", ".join(unknown))
    return tuple(by_name[name] for name in requested if name != DIRECT_MODEL_NAME)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model",
        choices=tuple(spec.name for spec in SPECS) + (DIRECT_MODEL_NAME,),
        action="append",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    requested = tuple(args.model or ())
    for spec in selected_specs(requested):
        manifest = build_fixture(output_dir, spec)
        print(
            "TVM_MODEL_FIXTURE "
            f"model={spec.name} commands={manifest['command_count']} "
            f"batches={manifest['batch_count']} "
            f"matrix_tasks={manifest['matrix_task_count']} "
            f"output_bytes={manifest['output_bytes']}",
            flush=True,
        )
    if DIRECT_MODEL_NAME in requested:
        manifest = build_direct_fixture(output_dir)
        print(
            "TVM_MODEL_FIXTURE "
            f"model={DIRECT_MODEL_NAME} commands={manifest['command_count']} "
            f"batches={manifest['batch_count']} "
            f"matrix_tasks={manifest['matrix_task_count']} "
            f"output_bytes={manifest['output_bytes']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
