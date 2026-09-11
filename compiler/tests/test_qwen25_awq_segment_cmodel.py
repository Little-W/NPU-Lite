from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.tvm_backend.awq_w4a8_lowering import (
    MatrixRequantProfileWindow,
    load_awq_gemm_safetensors,
    lower_awq_w4a8_linear,
)


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / ".work/models/qwen25_awq"
COMPOSITION = Path(os.environ.get(
    "NPU_QWEN25_COMPOSITION",
    ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v7",
))
RUNNER = ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_segment_cmodel_runner"


def _signed32(value: int) -> int:
    return value - (1 << 32) if value & (1 << 31) else value


def _rne_product(value: int, multiplier: int, shift: int) -> int:
    product = value * multiplier
    if shift == 0:
        return product
    magnitude = abs(product)
    quotient, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return -quotient if product < 0 else quotient


def _quantize(values: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(np.asarray(values, dtype=np.float64) / scale), -127, 127).astype(
        np.int8
    )


def _layer0_q_input(tokenizer_dir: Path) -> np.ndarray:
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "你好"}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    with safe_open(CHECKPOINT / "model.safetensors", framework="np") as handle:
        embedding = handle.get_tensor("model.embed_tokens.weight")[int(token_ids[-1])]
        norm = handle.get_tensor("model.layers.0.input_layernorm.weight")
    values = np.asarray(embedding, dtype=np.float32)
    weight = np.asarray(norm, dtype=np.float32)
    variance = np.mean(values * values, dtype=np.float32)
    return values * np.float32(1.0 / np.sqrt(variance + np.float32(1.0e-6))) * weight


def _expected_segment(
    segment: dict,
    activation: np.ndarray,
) -> np.ndarray:
    document = json.loads((COMPOSITION / "composition.json").read_text(encoding="utf-8"))
    linear = document["linears"][segment["linear_index"]]
    requant = segment.get("matrix_requant", {})
    record_format = requant.get("record_format")
    compact_requant = record_format in ("MQR2", "MQR3")
    ultra_compact_requant = record_format == "MQR3"
    record_bytes = int(requant.get("record_bytes", 192))
    name = linear["name"]
    weights = load_awq_gemm_safetensors(
        CHECKPOINT, name, group_size=int(linear["group_size"])
    )
    lowering = lower_awq_w4a8_linear(
        name,
        weights,
        activation_scale=float(linear["activation_scale"]),
        activation_zero_point=int(linear["activation_zero_point"]),
        output_scale=float(linear["output_scale"]),
        output_zero_point=int(linear["output_zero_point"]),
        parameter_ddr_base=0,
        profile_window=MatrixRequantProfileWindow(0, 0x10000),
        output_dtype=str(segment["runtime_io"]["output"]["dtype"]),
        profile_slots=(0x101, 0x102) if ultra_compact_requant
        else (1, 3) if compact_requant else (1, 4),
        compact_requant_profile=compact_requant,
        ultra_compact_requant_profile=ultra_compact_requant,
    )
    with __import__("safetensors").safe_open(
        CHECKPOINT / "model.safetensors", framework="np"
    ) as handle:
        bias_name = name + ".bias"
        bias = (
            np.asarray(handle.get_tensor(bias_name), dtype=np.float64)
            if bias_name in handle.keys()
            else np.zeros(weights.n, dtype=np.float64)
        )
    output_scale = float(linear["output_scale"])
    quantized_bias = np.rint(bias / output_scale).astype(np.int64)
    first, stop = (int(value) for value in segment["columns"])
    output_dtype = str(segment["runtime_io"]["output"]["dtype"])
    if output_dtype not in ("int8", "int16"):
        raise AssertionError(f"unsupported AWQ segment output dtype {output_dtype}")
    result = np.empty(
        stop - first, dtype=np.int8 if output_dtype == "int8" else "<i2"
    )
    records = {
        (matrix.column_start, matrix.group_index): lowering.mqr1_ddr_image[
            dma.record_index * record_bytes : (dma.record_index + 1) * record_bytes
        ]
        for dma, matrix in zip(
            lowering.parameter_dmas, lowering.matrix_commands, strict=True
        )
    }
    for output_index, column in enumerate(range(first, stop)):
        accumulated = int(quantized_bias[column])
        for group in range(weights.group_count):
            start = group * weights.group_size
            end = min(start + weights.group_size, weights.k)
            record = records[((column // 16) * 16, group)]
            lane = column % 16
            if ultra_compact_requant:
                word = struct.unpack_from("<I", record, lane * 4)[0]
                multiplier = (word & 0x003FFFFF) << 9
                shift = ((word >> 22) & 0x0F) + 23
                weight_zero = (word >> 26) & 0x0F
                if weight_zero >= 8:
                    weight_zero -= 16
                output_code = word >> 30
                limits = {
                    0: (-8, 7), 1: (-128, 127),
                    2: (-(1 << 31), (1 << 31) - 1),
                    3: (-32768, 32767),
                }
                weight_sum = 0
                input_zero = 0
                output_zero = 0
                clamp_min, clamp_max = limits[output_code]
            elif compact_requant:
                multiplier, encoded_shift, encoded_zero, weight_sum = (
                    struct.unpack_from("<IBBh", record, lane * 8)
                )
                shift = encoded_shift & 0x3F
                weight_zero = encoded_zero & 0x0F
                if weight_zero >= 8:
                    weight_zero -= 16
                output_code = encoded_shift >> 6
                limits = {
                    0: (-8, 7), 1: (-128, 127),
                    2: (-(1 << 31), (1 << 31) - 1),
                    3: (-32768, 32767),
                }
                input_zero = 0
                output_zero = 0
                clamp_min, clamp_max = limits[output_code]
            else:
                header = struct.unpack_from("<16I", record, 0)
                multiplier, shift, weight_zero, weight_sum = struct.unpack_from(
                    "<IBbh", record, 64 + lane * 8
                )
                input_zero = _signed32(header[2])
                output_zero = _signed32(header[3])
                clamp_min = _signed32(header[4])
                clamp_max = _signed32(header[5])
            a = activation[start:end].astype(np.int64)
            w = weights.signed_codes[start:end, column].astype(np.int64)
            raw = int(np.sum(a * w, dtype=np.int64))
            corrected = (
                raw
                - weight_zero * int(np.sum(a, dtype=np.int64))
                - input_zero * weight_sum
                + (end - start) * input_zero * weight_zero
            )
            accumulated += _rne_product(corrected, multiplier, shift)
            if group + 1 == weights.group_count:
                accumulated = max(clamp_min, min(clamp_max, accumulated + output_zero))
        result[output_index] = accumulated
    return result


@unittest.skipUnless(
    (CHECKPOINT / "model.safetensors").is_file()
    and (COMPOSITION / "composition.json").is_file(),
    "local Qwen2.5 AWQ composition is unavailable",
)
class Qwen25AwqSegmentCmodelTests(unittest.TestCase):
    def test_real_layer0_q_projection_segment_matches_integer_reference(self) -> None:
        composition = json.loads(
            (COMPOSITION / "composition.json").read_text(encoding="utf-8")
        )
        segment = composition["segments"][0]
        tokenizer_dir = Path(
            os.environ.get(
                "NPU_QWEN25_TOKENIZER",
                ROOT / ".work/models/qwen25_tokenizer",
            )
        )
        activation = _quantize(
            _layer0_q_input(tokenizer_dir),
            float(segment["runtime_io"]["activation"]["scale"]),
        )
        expected = _expected_segment(segment, activation)
        with tempfile.TemporaryDirectory(dir=ROOT / ".work/tmp") as temporary:
            temporary_path = Path(temporary)
            activation_path = temporary_path / "activation.i8"
            expected_path = temporary_path / "expected.i8"
            activation.tofile(activation_path)
            expected.tofile(expected_path)
            subprocess.run(
                ["make", "-C", "cmodel", "build/libnpu_cmodel.a"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            RUNNER.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-Wpedantic", "-Icmodel/include",
                    "compiler/tests/qwen25_awq_segment_cmodel_runner.c",
                    "cmodel/build/libnpu_cmodel.a", "-lm", "-o", str(RUNNER),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            command = segment["command_image"]
            weight = segment["weight_image"]
            parameter = segment["parameter_image"]
            completed = subprocess.run(
                [
                    str(RUNNER),
                    str(COMPOSITION / command["file"]), str(command["offset"]),
                    str(command["size_bytes"]),
                    str(COMPOSITION / "weights.w4.bin"), str(weight["offset"]),
                    str(weight["size_bytes"]),
                    str(COMPOSITION / composition["artifacts"]["parameters"]["file"]),
                    str(parameter["offset"]), str(parameter["size_bytes"]),
                    str(activation_path), str(activation.nbytes),
                    str(expected_path), str(expected.nbytes),
                    str(segment["output_l1"]["base"]),
                    "1" if expected.dtype == np.int8 else "2",
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("QWEN25_AWQ_SEGMENT_CMODEL_PASS", completed.stdout)
        print(completed.stdout.strip())


if __name__ == "__main__":
    unittest.main()
