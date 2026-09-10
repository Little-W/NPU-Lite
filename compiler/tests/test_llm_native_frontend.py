from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend.llm_native_frontend import (
    LlmFrontendError,
    build_decode_ir,
    load_qwen_spec,
)
from compiler.tvm_backend.quantization_contract import (
    MATRIX_COMPACT_REQUANT_MARKER,
    MATRIX_COMPACT_REQUANT_RECORD_BYTES,
    MATRIX_REQUANT_HEADER_BYTES,
    MATRIX_REQUANT_RECORD_BYTES,
    MatrixRequantEntry,
    MatrixRequantHeader,
    awq_matrix_contract,
    matrix_fixed_point,
    pack_matrix_compact_requant_record,
    pack_matrix_requant_record,
    signed_int4_code,
    signed_int4_zero_point,
)


class LlmNativeFrontendTests(unittest.TestCase):
    def test_qwen25_has_no_numeric_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 896,
                "intermediate_size": 4864, "num_hidden_layers": 24,
                "num_attention_heads": 14, "num_key_value_heads": 2,
                "vocab_size": 151936,
            }), encoding="utf-8")
            schedule = build_decode_ir(load_qwen_spec(config), max_context=64)
            with self.assertRaisesRegex(LlmFrontendError, "requires an AWQ"):
                load_qwen_spec(config, require_awq=True)
        self.assertEqual(schedule["host_numeric_operations"], 0)
        self.assertEqual(schedule["runtime_inputs"], ["token_id", "position", "valid_context"])
        self.assertEqual(sum(op["macro"] == "GROUPED_LINEAR" for op in schedule["operations"]), 24 * 7 + 1)
        self.assertFalse(any(op["engine"] == "host" for op in schedule["operations"]))

    def test_awq_is_normalized_to_affine_w4a8(self) -> None:
        contract = awq_matrix_contract({
            "quant_method": "awq", "bits": 4, "group_size": 128,
            "zero_point": True, "version": "gemm",
        }).as_dict()
        self.assertEqual(contract["weight"]["scheme"], "affine")
        self.assertEqual(contract["weight"]["storage_dtype"], "uint4")
        self.assertEqual(contract["weight"]["group_size"], 128)
        self.assertEqual(contract["activation"]["storage_dtype"], "int8")
        self.assertEqual(contract["requant_owner"], "matrix")
        self.assertEqual(signed_int4_code(0), -8)
        self.assertEqual(signed_int4_code(15), 7)
        self.assertEqual(signed_int4_zero_point(8), 0)

    def test_qwen_awq_config_reaches_native_ir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 896,
                "intermediate_size": 4864, "num_hidden_layers": 24,
                "num_attention_heads": 14, "num_key_value_heads": 2,
                "vocab_size": 151936,
                "quantization_config": {
                    "quant_method": "awq", "bits": 4, "group_size": 128,
                    "zero_point": True, "version": "gemm",
                },
            }), encoding="utf-8")
            schedule = build_decode_ir(
                load_qwen_spec(config, require_awq=True), max_context=64
            )
        quantization = schedule["model"]["matrix_quantization"]
        self.assertEqual(quantization["weight"]["group_size"], 128)
        self.assertEqual(quantization["zero_point_correction"], "matrix_epilogue")
        staging = schedule["matrix_parameter_staging"]
        self.assertEqual(staging["record_bytes"], 192)
        self.assertEqual(staging["resident_profile_slots"], [1, 4])
        self.assertEqual(staging["param_lock"], 0)
        self.assertEqual(staging["cpu_parameter_copies"], 0)

    def test_matrix_requant_binary_contract(self) -> None:
        multiplier, shift = matrix_fixed_point(0.0078125)
        header = MatrixRequantHeader(
            output_dtype="int8", input_zero_point=-3, output_zero_point=5,
            activation_min=-120, activation_max=119, group_size=128,
            entry_count=16, per_output_channel=True,
        ).pack()
        entry = MatrixRequantEntry(
            multiplier=multiplier, shift=shift,
            weight_zero_point=-2, weight_sum=117,
        ).pack()
        self.assertEqual(len(header), MATRIX_REQUANT_HEADER_BYTES)
        self.assertEqual(len(entry), 8)
        self.assertEqual(int.from_bytes(header[:4], "little"), 0x3152514D)
        record = pack_matrix_requant_record(
            MatrixRequantHeader(
                output_dtype="int8", input_zero_point=-3, output_zero_point=5,
                activation_min=-120, activation_max=119, group_size=128,
                entry_count=1, per_output_channel=False,
            ),
            [MatrixRequantEntry(
                multiplier=multiplier, shift=shift,
                weight_zero_point=-2, weight_sum=117,
            )],
        )
        self.assertEqual(len(record), MATRIX_REQUANT_RECORD_BYTES)
        self.assertEqual(record[64:72], record[-8:])

    def test_compact_matrix_requant_binary_contract(self) -> None:
        multiplier, shift = matrix_fixed_point(0.0078125)
        record = pack_matrix_compact_requant_record(
            MatrixRequantHeader(
                output_dtype="int16", input_zero_point=0,
                output_zero_point=0, activation_min=-32768,
                activation_max=32767, group_size=128, entry_count=16,
                per_output_channel=True,
            ),
            [
                MatrixRequantEntry(
                    multiplier=multiplier, shift=shift,
                    weight_zero_point=(index & 15) - 8, weight_sum=index,
                )
                for index in range(16)
            ],
        )
        self.assertEqual(len(record), MATRIX_COMPACT_REQUANT_RECORD_BYTES)
        for index in range(16):
            entry = record[index * 8 : index * 8 + 8]
            self.assertEqual(entry[4] >> 6, 3)
            self.assertEqual(entry[4] & 0x3F, shift)
            self.assertEqual(entry[5] & 0xF0, MATRIX_COMPACT_REQUANT_MARKER)
