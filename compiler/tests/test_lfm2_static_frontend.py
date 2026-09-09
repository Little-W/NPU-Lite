from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_final_token
import lfm2_static_frontend
import npu_model_compiler
import tvm_relax_backend
import integer_requant

from compiler.examples.qwen3_int8.run import CModelRuntime

MODEL = (
    ROOT.parent
    / ".work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
)
CALIBRATION = (
    ROOT.parent / ".work/lfm2_export_20260909/lfm2.calibration.json"
)


class LFM2StaticParameterPayloadTests(unittest.TestCase):
    def test_ffn_silu_static_parameter_uses_qact_lut_marker(self) -> None:
        entry = {
            "gate_requant_global_byte_offset": 0,
            "up_requant_global_byte_offset": 64,
            "silu_global_byte_offset": 128,
            "multiply_requant_global_byte_offset": 192,
            "residual_requant_global_byte_offset": 256,
            "gate_output_scale": 0.125,
            "up_output_scale": 0.25,
            "silu_output_scale": 1.0 / 256.0,
            "product_accumulator_scale": 0.03125,
            "multiply_output_scale": 0.125,
            "residual_output_scale": 0.5,
        }
        plan = {"ffn_static_parameters": {"entries": {"0": entry}}}

        payloads = dict(lfm2_static_frontend._ffn_static_parameter_payloads(plan))
        legacy_silu = integer_requant.prepare_qactivation_parameters(
            0.125, 0, 1.0 / 256.0, 0, "int8"
        ).pack()

        self.assertEqual(len(payloads[128]), 64)
        self.assertEqual(
            struct.unpack("<I", payloads[128][:4])[0],
            integer_requant.QACT_LUT_PARAMS_MAGIC,
        )
        self.assertEqual(payloads[128][4:], legacy_silu[4:])
        self.assertIn("silu_sha256", entry)


class LFM2TokenizerOutputTests(unittest.TestCase):
    def test_weight_export_writes_validated_final_token_static_qnorm_patch(
        self,
    ) -> None:
        """The generic exporter consumes the tail builder's compile-time record.

        This deliberately uses a two-tensor toy source and a mocked tail
        document.  It proves the export boundary without rewriting the real
        265 MiB LFM2 image for every unit-test invocation.
        """

        norm_raw = struct.pack("<4f", 1.0, -2.0, 3.0, -4.0)
        lm_head_raw = struct.pack("<f", 0.125)
        tensors = (
            lfm2_static_frontend.lfm2_gguf.GGUFTensor(
                "token_embd_norm.weight",
                (4,),
                lfm2_static_frontend.lfm2_gguf.GGML_TYPE_F32,
                0,
                len(norm_raw),
            ),
            lfm2_static_frontend.lfm2_gguf.GGUFTensor(
                "token_embd.weight",
                (1,),
                lfm2_static_frontend.lfm2_gguf.GGML_TYPE_F32,
                len(norm_raw),
                len(lm_head_raw),
            ),
        )
        model = lfm2_static_frontend.lfm2_gguf.GGUFModel(
            version=3, metadata={}, tensors=tensors, data_offset=0
        )
        bindings = [
            {
                "name": "token_embd_norm.weight",
                "shape": [4],
                "export_format": "raw_f32",
                "payload_bytes": len(norm_raw),
                "export_byte_offset": 0,
                "export_bytes": len(norm_raw),
            },
            {
                "name": "token_embd.weight",
                "shape": [1],
                "export_format": "raw_f32",
                "payload_bytes": len(lm_head_raw),
                "export_byte_offset": 0x100,
                "export_bytes": len(lm_head_raw),
            },
        ]
        payload = bytes(range(64))
        patch = {
            "name": "final_norm_to_lm_head_qnorm",
            "global_byte_offset": 0x40,
            "weight_window": 0,
            "window_byte_offset": 0x40,
            "bytes": len(payload),
            "data": list(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "compile_time_only": True,
        }
        tail_document = {
            "metadata": {
                "artifact_kind": "lfm2_final_token_tail_cmd128",
                "tail_executable": True,
                "runtime_cpu_bytes_per_token": 4,
                "runtime_cpu_scalar_result_bytes_per_token": 4,
                "runtime_cpu_large_tensor_bytes_per_token": 0,
                "runtime_cpu_vector_math": False,
                "runtime_cpu_float_math": False,
                "command_count": 7,
                "final_norm_calibration_scale": 0.5,
                "lm_head_input_scale": 1.0,
                "static_weight_patches": [patch],
            }
        }

        def make_plan() -> dict:
            return {
                "external_constants": [dict(binding) for binding in bindings],
                "linear_plans": {},
                "totals": {
                    "external_weight_image_bytes": 0x200,
                    "weight_window_count": 1,
                },
                "calibration": {
                    "activation_scales": {"final_norm": 0.5},
                    "linear_input_scales": {"token_embd.weight": 1.0},
                },
                "rmsnorm_static_parameters": {
                    "entries": {
                        "final_norm": {
                            "gamma_tensor": "token_embd_norm.weight",
                            "allocation_end": 0x40,
                        }
                    }
                },
                "capability_gates": {
                    "activation_calibration_bound": True,
                    "static_rmsnorm_parameter_layout_available": True,
                    "external_constant_codegen_connected": False,
                    "final_token_tail_kernel_available": False,
                    "final_token_static_weight_patches_bound": False,
                    "final_token_static_weight_patches_written": False,
                },
                "integration_gaps": [
                    "stream native packed weights into external DDR artifacts without CPU copies",
                    "write calibrated Final Norm-to-LM Head static QNorm patch into external weight image",
                ],
            }

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.gguf.data"
            output = Path(directory) / "weights.bin"
            source.write_bytes(norm_raw + lm_head_raw)
            plan = make_plan()
            with (
                mock.patch.object(
                    lfm2_static_frontend,
                    "_rmsnorm_static_parameter_payloads",
                    return_value=[],
                ),
                mock.patch.object(
                    lfm2_final_token,
                    "build_final_token_kernel_document",
                    return_value=tail_document,
                ) as build_tail,
            ):
                artifact = lfm2_static_frontend.write_external_weight_image(
                    source, model, plan, output
                )
            build_tail.assert_called_once_with(plan)
            image = output.read_bytes()

            complete_program = {
                "metadata": {
                    "artifact_kind": "lfm2_static_decode_token_cmd128",
                    "tail_static_weight_patches": [dict(patch)],
                    "runtime_cpu_bytes_per_token": 8,
                    "runtime_cpu_scalar_payload_bytes_per_token": 8,
                    "intermediate_cpu_copy_bytes": 0,
                    "runtime_cpu_large_tensor_bytes_per_token": 0,
                    "runtime_cpu_vector_math": False,
                    "runtime_cpu_floating_point_math": False,
                },
                "stages": [
                    {
                        "stage": "final_token_tail",
                        "static_weight_patches": [dict(patch)],
                        "static_weight_patch_application": "common_weight_exporter",
                    }
                ],
            }
            flattened_program = {
                "metadata": {
                    "artifact_kind": "lfm2_static_decode_token_cmd128",
                    "static_weight_patches": [dict(patch)],
                    "tail_static_weight_patch_application": "common_weight_exporter",
                    "runtime_cpu_bytes_per_token": 8,
                    "runtime_cpu_large_tensor_bytes_per_token": 0,
                    "intermediate_cpu_copy_bytes": 0,
                    "runtime_cpu_vector_math": False,
                    "runtime_cpu_floating_point_math": False,
                }
            }
            flattened_patches, flattened_source = (
                lfm2_static_frontend._program_final_token_patch_source(
                    flattened_program
                )
            )
            self.assertEqual(flattened_patches, [patch])
            self.assertEqual(
                flattened_source["source_canonical_location"],
                "program_document.metadata.static_weight_patches",
            )
            composed_output = Path(directory) / "composed.bin"
            composed_plan = make_plan()
            with (
                mock.patch.object(
                    lfm2_static_frontend,
                    "_rmsnorm_static_parameter_payloads",
                    return_value=[],
                ),
                mock.patch.object(
                    lfm2_final_token,
                    "build_final_token_kernel_document",
                    side_effect=AssertionError(
                        "a supplied complete program must not rebuild its tail"
                    ),
                ),
            ):
                composed_artifact = (
                    lfm2_static_frontend.write_external_weight_image(
                        source,
                        model,
                        composed_plan,
                        composed_output,
                        program_document=complete_program,
                    )
                )
            self.assertEqual(composed_output.read_bytes()[0x40:0x80], payload)
            self.assertEqual(
                composed_plan["final_token_static_weight_patches"]["source"],
                "complete_program_document",
            )
            self.assertEqual(
                len(
                    composed_plan["final_token_static_weight_patches"][
                        "source_locations"
                    ]
                ),
                2,
            )
            self.assertEqual(
                composed_artifact["final_token_static_weight_patch_count"], 1
            )

            conflicting_payload = bytes([0xA5] * 64)
            conflicting_patch = {
                **patch,
                "data": list(conflicting_payload),
                "sha256": hashlib.sha256(conflicting_payload).hexdigest(),
            }
            conflicting_program = {
                **complete_program,
                "stages": [
                    {
                        "stage": "final_token_tail",
                        "static_weight_patches": [conflicting_patch],
                        "static_weight_patch_application": "common_weight_exporter",
                    }
                ],
            }
            conflicting_output = Path(directory) / "conflicting.bin"
            with (
                mock.patch.object(
                    lfm2_static_frontend,
                    "_rmsnorm_static_parameter_payloads",
                    return_value=[],
                ),
                self.assertRaisesRegex(
                    lfm2_static_frontend.LFM2FrontendError,
                    "mismatched final-token static patch lists",
                ),
            ):
                lfm2_static_frontend.write_external_weight_image(
                    source,
                    model,
                    make_plan(),
                    conflicting_output,
                    program_document=conflicting_program,
                )
            self.assertFalse(conflicting_output.exists())

            bad_document = {
                "metadata": {
                    **tail_document["metadata"],
                    "static_weight_patches": [
                        {**patch, "sha256": "0" * 64}
                    ],
                }
            }
            rejected = Path(directory) / "rejected.bin"
            with (
                mock.patch.object(
                    lfm2_static_frontend,
                    "_rmsnorm_static_parameter_payloads",
                    return_value=[],
                ),
                mock.patch.object(
                    lfm2_final_token,
                    "build_final_token_kernel_document",
                    return_value=bad_document,
                ),
                self.assertRaisesRegex(
                    lfm2_static_frontend.LFM2FrontendError,
                    "checksum does not match",
                ),
            ):
                lfm2_static_frontend.write_external_weight_image(
                    source, model, make_plan(), rejected
                )
            self.assertFalse(rejected.exists())

        self.assertEqual(image[0x40:0x80], payload)
        self.assertEqual(artifact["final_token_static_weight_patch_count"], 1)
        self.assertEqual(artifact["final_token_static_weight_patch_bytes"], 64)
        self.assertTrue(artifact["final_token_static_weight_patches_written"])
        self.assertTrue(plan["capability_gates"]["final_token_tail_kernel_available"])
        self.assertTrue(
            plan["capability_gates"]["final_token_static_weight_patches_bound"]
        )
        self.assertTrue(
            plan["capability_gates"]["final_token_static_weight_patches_written"]
        )
        self.assertEqual(plan["final_token_static_weight_patches"]["patch_count"], 1)
        self.assertNotIn("data", plan["final_token_static_weight_patches"]["patches"][0])
        self.assertEqual(
            plan["final_token_static_weight_patch_artifact"]["weight_artifact"],
            "weights.bin",
        )
        self.assertEqual(plan["integration_gaps"], [])

    def test_native_q6_embedding_rows_preserve_codes_and_scales(self) -> None:
        q6_raw = bytearray(210)
        for index in range(16):
            q6_raw[192 + index] = (index + 1) & 0x7F
        struct.pack_into("<e", q6_raw, 208, 0.25)
        packed = lfm2_static_frontend.lfm2_gguf.pack_q6_k_embedding_rows(
            bytes(q6_raw), 256, 1
        )
        delta, scales, values = (
            lfm2_static_frontend.lfm2_gguf.decode_q6_k_block_components(
                bytes(q6_raw)
            )
        )
        self.assertEqual(packed.code_bytes, 256)
        self.assertEqual(packed.scale_byte_offset, 256)
        self.assertEqual(packed.row_bytes, 512)
        self.assertEqual(
            packed.image[:256], bytes(value & 0xFF for value in values)
        )
        for index, scale in enumerate(scales):
            actual = struct.unpack_from(
                "<f", packed.image, packed.scale_byte_offset + index * 16
            )[0]
            self.assertEqual(actual, delta * scale)

    def test_external_weight_image_writes_planned_native_layouts(self) -> None:
        q4_raw = struct.pack("<e", 0.5) + bytes([0x88] * 16)
        q6_raw = bytearray(210)
        for index in range(16):
            q6_raw[192 + index] = 1
        struct.pack_into("<e", q6_raw, 208, 0.25)
        f32_raw = struct.pack("<ff", 1.0, -2.0)
        source_image = q4_raw + bytes(q6_raw) + f32_raw
        tensors = (
            lfm2_static_frontend.lfm2_gguf.GGUFTensor(
                "q4", (32, 1),
                lfm2_static_frontend.lfm2_gguf.GGML_TYPE_Q4_0,
                0, len(q4_raw),
            ),
            lfm2_static_frontend.lfm2_gguf.GGUFTensor(
                "q6", (256, 1),
                lfm2_static_frontend.lfm2_gguf.GGML_TYPE_Q6_K,
                len(q4_raw), len(q6_raw),
            ),
            lfm2_static_frontend.lfm2_gguf.GGUFTensor(
                "norm", (2,),
                lfm2_static_frontend.lfm2_gguf.GGML_TYPE_F32,
                len(q4_raw) + len(q6_raw), len(f32_raw),
            ),
        )
        model = lfm2_static_frontend.lfm2_gguf.GGUFModel(
            version=3, metadata={}, tensors=tensors, data_offset=0
        )
        linear_plans = {
            tensor.name: lfm2_static_frontend._linear_plan(tensor)
            for tensor in tensors[:2]
        }
        linear_plans["q4"]["activation_scale"] = 0.25
        linear_plans["q6"]["activation_scale"] = 0.5
        bindings = [
            lfm2_static_frontend._weight_binding(
                model, tensor, linear_plans.get(tensor.name)
            )
            for tensor in tensors
        ]
        image_bytes, window_count = lfm2_static_frontend._assign_weight_windows(
            bindings, linear_plans
        )
        plan = {
            "external_constants": bindings,
            "linear_plans": linear_plans,
            "embedding_lookup": {
                "tensor": "q6",
                "image_bytes": 512,
            },
            "totals": {
                "external_weight_image_bytes": image_bytes,
                "weight_window_count": window_count,
            },
            "capability_gates": {
                "external_constant_codegen_connected": False,
                "native_embedding_image_codegen_connected": False,
                "linear_activation_scales_bound": True,
            },
            "integration_gaps": [
                "stream native packed weights into external DDR artifacts without CPU copies",
                "emit native Q6 embedding input-region artifact",
            ],
        }

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.bin"
            output = Path(directory) / "weights.bin"
            embedding_output = Path(directory) / "embedding.bin"
            source.write_bytes(source_image)
            artifact = lfm2_static_frontend.write_external_weight_image(
                source, model, plan, output
            )
            embedding_artifact = (
                lfm2_static_frontend.write_native_q6_embedding_image(
                    source, model, plan, embedding_output
                )
            )
            image = output.read_bytes()
            embedding_image = embedding_output.read_bytes()

        expected_q4 = lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
            q4_raw, 32, 1
        )
        expected_q6 = lfm2_static_frontend.lfm2_gguf.pack_q6_k_direct_w6a8(
            bytes(q6_raw), 256, 1
        )
        expected = [
            expected_q4.weight_bytes
            + lfm2_static_frontend._fold_binary32_scales(
                expected_q4.scale_bytes, 0.25
            ),
            expected_q6.weight_bytes
            + lfm2_static_frontend._fold_binary32_scales(
                expected_q6.scale_bytes, 0.5
            ),
            f32_raw,
        ]
        for binding, tensor_image in zip(bindings, expected):
            offset = binding["export_byte_offset"]
            self.assertEqual(image[offset : offset + len(tensor_image)], tensor_image)
        self.assertEqual(len(image), image_bytes)
        self.assertEqual(artifact["bytes"], image_bytes)
        self.assertTrue(artifact["linear_activation_scales_folded"])
        self.assertFalse(artifact["cpu_runtime_copy_required"])
        expected_embedding = (
            lfm2_static_frontend.lfm2_gguf.pack_q6_k_embedding_rows(
                bytes(q6_raw), 256, 1
            )
        )
        self.assertEqual(embedding_image, expected_embedding.image)
        self.assertEqual(embedding_artifact["record_bytes"], 512)
        self.assertEqual(embedding_artifact["cpu_runtime_index_bytes_per_token"], 4)
        self.assertTrue(plan["capability_gates"]["external_constant_codegen_connected"])
        self.assertTrue(
            plan["capability_gates"]["native_embedding_image_codegen_connected"]
        )
        self.assertEqual(plan["integration_gaps"], [])

    def test_synthetic_bytelevel_table_and_generated_c_compile(self) -> None:
        model = lfm2_static_frontend.lfm2_gguf.GGUFModel(
            version=3,
            metadata={
                "tokenizer.ggml.tokens": ["ä½ł", "å¥½", "<eos>"],
                "tokenizer.ggml.token_type": [1, 1, 3],
                "tokenizer.ggml.eos_token_id": 2,
            },
            tensors=(),
            data_offset=0,
        )
        image, metadata = lfm2_static_frontend.build_tokenizer_image(model)
        self.assertEqual(metadata["vocab_size"], 3)
        self.assertEqual(metadata["eos_token_id"], 2)
        self.assertEqual(image[:8], lfm2_static_frontend.TOKENIZER_MAGIC)
        records_offset = struct.unpack_from("<Q", image, 24)[0]
        blob_offset = struct.unpack_from("<Q", image, 32)[0]

        pieces = []
        flags = []
        for token_id in range(3):
            offset, byte_count, token_flags, _reserved = struct.unpack_from(
                "<IIII",
                image,
                records_offset
                + token_id * lfm2_static_frontend.TOKENIZER_RECORD_BYTES,
            )
            pieces.append(image[blob_offset + offset : blob_offset + offset + byte_count])
            flags.append(token_flags)
        self.assertEqual(pieces, ["你".encode(), "好".encode(), b""])
        self.assertEqual(flags, [0, 0, 3])

        c_compiler = shutil.which("cc")
        if c_compiler is None:
            return
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "lfm2_350m_decode_token_stream.c"
            header = Path(directory) / "lfm2_350m_decode_token_stream.h"
            source.write_bytes(
                lfm2_static_frontend.build_streaming_output_source()
            )
            header.write_bytes(
                lfm2_static_frontend.build_streaming_output_header()
            )
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    directory,
                    "-c",
                    str(source),
                    "-o",
                    str(Path(directory) / "stream.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )


@unittest.skipUnless(MODEL.exists(), "local LFM2.5 GGUF is unavailable")
class LFM2StaticFrontendTests(unittest.TestCase):
    def test_complete_static_calibration_binds_all_real_graph_scales(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        activation_names = lfm2_static_frontend._required_activation_scale_names(
            plan
        )
        profile = {
            "format": lfm2_static_frontend.CALIBRATION_FORMAT,
            "format_version": 1,
            "model": {"source_sha256": plan["model"]["source_sha256"]},
            "calibration_tokens": [1, 6, 7],
            "activation_scales": {
                name: 0.25 for name in activation_names
            },
            "linear_input_scales": {
                name: 0.25
                for name in plan["linear_plans"]
            },
        }
        bound = lfm2_static_frontend.apply_static_calibration_profile(
            plan, profile
        )
        self.assertEqual(bound["activation_scale_count"], 299)
        self.assertEqual(bound["linear_input_scale_count"], 93)
        self.assertFalse(bound["runtime_scale_estimation"])
        self.assertTrue(plan["capability_gates"]["activation_calibration_bound"])
        self.assertTrue(
            plan["capability_gates"]["linear_activation_scales_bound"]
        )
        self.assertTrue(
            plan["capability_gates"][
                "static_shortconv_parameter_layout_available"
            ]
        )
        self.assertEqual(
            plan["shortconv_static_parameters"]["entry_count"], 10
        )
        self.assertTrue(
            plan["capability_gates"]["static_ffn_parameter_layout_available"]
        )
        self.assertEqual(plan["ffn_static_parameters"]["entry_count"], 16)
        self.assertEqual(
            plan["ffn_static_parameters"]["additional_parameter_bytes"],
            5120,
        )
        self.assertTrue(
            plan["capability_gates"]["attention_front_kernel_available"]
        )
        self.assertEqual(
            plan["attention_static_parameters"]["entry_count"], 6
        )
        self.assertEqual(
            plan["attention_static_parameters"]["additional_parameter_bytes"],
            2688,
        )
        self.assertEqual(plan["rotary_coefficient_layout"]["entry_count"], 12)
        self.assertEqual(
            plan["rotary_coefficient_layout"]["bytes"], 3_145_728
        )
        self.assertEqual(plan["kv_cache_layout"]["region_bytes"], 15_728_640)
        for layer in plan["layers"]:
            if layer["kind"] != "attention":
                continue
            front_names = {
                f"layer_{layer['index']}_{suffix}"
                for suffix in (
                    "mixer_norm",
                    "query_projection",
                    "key_projection",
                    "value_projection",
                    "query_norm",
                    "key_norm",
                    "query_rope",
                    "key_rope",
                    "kv_append",
                )
            }
            for operation in layer["operations"]:
                if operation["name"] in front_names:
                    self.assertEqual(
                        operation["lowering_status"],
                        "executable_attention_front_cmd128_available",
                    )
                    self.assertEqual(
                        operation["instruction_template"],
                        "build_attention_front_kernel_document",
                    )
        for layer_index in range(16):
            ffn_document = lfm2_static_frontend.build_ffn_layer_kernel_document(
                plan,
                layer_index,
                input_residual_fp32_l1_addr=0x68000,
                input_residual_int8_l1_addr=0x6A000,
                output_residual_fp32_l1_addr=0x69000,
                output_residual_int8_l1_addr=0x6A400,
                restore_weight_window=True,
            )
            ffn_operations, _ffn_image = (
                lfm2_static_frontend.npu_assembler.compile_document(
                    ffn_document
                )
            )
            self.assertGreaterEqual(len(ffn_operations), 3250)
            self.assertLessEqual(len(ffn_operations), 3253)
            self.assertEqual(
                ffn_document["metadata"]["final_weight_window"], 0
            )
            self.assertEqual(
                ffn_document["metadata"]["intermediate_cpu_copy_bytes"], 0
            )
        shortconv_layers = [
            int(layer["index"])
            for layer in plan["layers"]
            if layer["kind"] == "shortconv"
        ]
        self.assertEqual(len(shortconv_layers), 10)
        for ordinal, layer_index in enumerate(shortconv_layers):
            mixer_document = (
                lfm2_static_frontend.build_shortconv_mixer_layer_kernel_document(
                    plan,
                    layer_index,
                    input_residual_fp32_l1_addr=0x68000,
                    input_residual_int8_l1_addr=0x6A000,
                    output_residual_fp32_l1_addr=0x69000,
                    output_residual_int8_l1_addr=0x6A400,
                    persistent_state_l1_addr=(
                        lfm2_static_frontend.SHORTCONV_STATE_L1_BASE
                        + ordinal * lfm2_static_frontend.SHORTCONV_STATE_BYTES
                    ),
                    restore_weight_window=True,
                )
            )
            mixer_operations, _mixer_image = (
                lfm2_static_frontend.npu_assembler.compile_document(
                    mixer_document
                )
            )
            self.assertGreaterEqual(len(mixer_operations), 1145)
            self.assertLessEqual(len(mixer_operations), 1147)
            self.assertEqual(
                mixer_document["metadata"]["final_weight_window"], 0
            )
            self.assertEqual(
                mixer_document["metadata"]["intermediate_cpu_copy_bytes"], 0
            )
            layer_document = (
                lfm2_static_frontend.build_shortconv_layer_kernel_document(
                    plan,
                    layer_index,
                    input_residual_fp32_l1_addr=0x68000,
                    input_residual_int8_l1_addr=0x6A000,
                    output_residual_fp32_l1_addr=0x69000,
                    output_residual_int8_l1_addr=0x6A400,
                    persistent_state_l1_addr=(
                        lfm2_static_frontend.SHORTCONV_STATE_L1_BASE
                        + ordinal * lfm2_static_frontend.SHORTCONV_STATE_BYTES
                    ),
                    restore_weight_window=True,
                )
            )
            layer_operations, _layer_image = (
                lfm2_static_frontend.npu_assembler.compile_document(
                    layer_document
                )
            )
            self.assertGreaterEqual(len(layer_operations), 4395)
            self.assertLessEqual(len(layer_operations), 4398)
            self.assertEqual(
                layer_document["metadata"]["final_weight_window"], 0
            )
            self.assertEqual(
                layer_document["metadata"]["intermediate_cpu_copy_bytes"], 0
            )
        self.assertNotIn(
            "bind complete static W4A8 activation calibration",
            plan["integration_gaps"],
        )
        self.assertEqual(
            plan["linear_plans"]["blk.0.shortconv.in_proj.weight"][
                "activation_scale"
            ],
            0.25,
        )
        document = lfm2_static_frontend.build_native_linear_kernel_document(
            plan, "blk.0.shortconv.in_proj.weight"
        )
        self.assertEqual(document["metadata"]["activation_scale"], 0.25)
        self.assertEqual(
            document["metadata"]["scale_application"],
            "fold_into_native_weight_scale_records_at_export",
        )

        invalid = dict(profile)
        invalid["linear_input_scales"] = dict(profile["linear_input_scales"])
        invalid["linear_input_scales"].pop("token_embd.weight")
        with self.assertRaisesRegex(
            lfm2_static_frontend.LFM2FrontendError,
            "calibration linear coverage mismatch",
        ):
            lfm2_static_frontend.apply_static_calibration_profile(
                lfm2_static_frontend.build_export_plan(MODEL), invalid
            )

    def test_real_calibrated_rmsnorm_matches_cmodel(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        activation_names = lfm2_static_frontend._required_activation_scale_names(
            plan
        )
        profile = {
            "format": lfm2_static_frontend.CALIBRATION_FORMAT,
            "format_version": 1,
            "model": {"source_sha256": plan["model"]["source_sha256"]},
            "calibration_tokens": [1],
            "activation_scales": {
                name: (0.125 if name == "token_embedding" else 0.25)
                for name in activation_names
            },
            "linear_input_scales": {
                name: 0.25 for name in plan["linear_plans"]
            },
        }
        with self.assertRaisesRegex(
            lfm2_static_frontend.LFM2FrontendError,
            "bound calibration profile",
        ):
            lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, "layer_0_mixer_norm"
            )
        lfm2_static_frontend.apply_static_calibration_profile(plan, profile)
        description = lfm2_static_frontend.build_real_rmsnorm_description(
            MODEL, plan, "layer_0_mixer_norm"
        )
        metadata = description["metadata"]
        self.assertEqual(metadata["gamma_tensor"], "blk.0.attn_norm.weight")
        self.assertEqual(metadata["shape"], [1, 1024])
        self.assertEqual(metadata["input_scale"], 0.125)
        self.assertEqual(metadata["output_scale"], 0.25)
        self.assertFalse(metadata["runtime_parameter_math"])
        self.assertTrue(plan["capability_gates"]["real_rmsnorm_kernel_available"])
        self.assertNotIn(
            "bind calibrated real RMSNorm kernels", plan["integration_gaps"]
        )
        self.assertEqual(
            lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, "layer_2_query_norm"
            )["metadata"]["shape"],
            [16, 64],
        )
        self.assertEqual(
            lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, "layer_2_key_norm"
            )["metadata"]["shape"],
            [8, 64],
        )
        self.assertEqual(
            lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, "final_norm"
            )["metadata"]["shape"],
            [1, 1024],
        )
        result = tvm_relax_backend.compile_relax_function(
            description,
            npu_model_compiler.TargetConfig(ddr_bytes=1 << 24),
        )
        norm_operations = [
            operation
            for operation in result.assembled_operations
            if operation.engine_opcode == 0x82
        ]
        self.assertEqual(len(norm_operations), 8)
        self.assertEqual(
            [(operation.payload >> 1) & 0x7 for operation in norm_operations],
            [1, 1, 1, 2, 5, 5, 5, 6],
        )

        values = np.resize(
            np.asarray([-127, -63, -5, 0, 3, 47, 126], dtype=np.int8),
            1024,
        ).reshape(1, 1024)
        gamma_codes = np.asarray(
            description["constants"][0]["data"], dtype=np.int8
        )
        input_scale = np.float32(metadata["input_scale"])
        gamma_scale = np.float32(metadata["gamma_scale"])
        output_scale = np.float32(metadata["output_scale"])
        epsilon = np.float32(metadata["epsilon"])
        real_input = values.astype(np.float32) * input_scale
        real_gamma = gamma_codes.astype(np.float32) * gamma_scale
        expected_fp32 = (
            real_input
            / np.sqrt(
                np.mean(
                    real_input * real_input,
                    axis=-1,
                    keepdims=True,
                    dtype=np.float32,
                )
                + epsilon
            )
            * real_gamma
        )
        expected = np.clip(
            np.rint(expected_fp32 / output_scale), -128, 127
        ).astype(np.int8)
        with CModelRuntime() as runtime:
            actual = runtime.invoke_many(
                result, result.constant_image, [values]
            )[0]
            cycles = runtime.counters()["cycles"]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(cycles, 3045)

    def test_real_shortconv_weights_run_in_generated_cmodel_kernel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        description = (
            lfm2_static_frontend.build_real_shortconv_core_description(
                MODEL, plan, 0
            )
        )
        self.assertEqual(
            description["metadata"]["source_tensor"],
            "blk.0.shortconv.conv.weight",
        )
        self.assertFalse(description["metadata"]["runtime_weight_reorder"])

        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
            MODEL, model, "blk.0.shortconv.conv.weight"
        )
        weights = struct.unpack("<3072f", raw)

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        expected = bytearray()
        for channel in range(1024):
            tile = channel // 256
            column = channel % 256
            offset = tile + column % 16
            accumulator = f32(0.0)
            for tap, value in enumerate((10 + offset, 20 + offset, 30 + offset)):
                product = f32(float(value) * weights[channel * 3 + tap])
                accumulator = f32(accumulator + product)
            expected.extend(struct.pack("<f", accumulator))

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            source_path = case / "shortconv.json"
            source_path.write_text(json.dumps(description), encoding="utf-8")
            files, result = tvm_relax_backend.output_artifacts(
                source_path,
                npu_model_compiler.TargetConfig(),
                False,
            )
            for name, content in files.items():
                (case / name).write_bytes(content)
            self.assertEqual(len(result.tasks), 93)

            expected_path = case / "expected.bin"
            expected_path.write_bytes(expected)
            runner = case / "shortconv_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-fexcess-precision=standard",
                    "-I",
                    str(cmodel / "include"),
                    "-I",
                    str(case),
                    str(ROOT / "tests" / "lfm2_shortconv_cmodel_runner.c"),
                    str(case / "shortconv_model.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner), str(expected_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "LFM2 real ShortConv core: 1024/1024 channels correct",
                completed.stdout,
            )
            self.assertIn("commands=93", completed.stdout)
            self.assertIn("cycles=20454", completed.stdout)

    def test_real_q6_embedding_kernel_matches_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        plan = lfm2_static_frontend.build_export_plan(MODEL)
        document = (
            lfm2_static_frontend.build_native_q6_embedding_kernel_document(
                plan
            )
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 6)
        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        tensor = model.tensor("token_embd.weight")
        row_source_bytes = tensor.byte_count // tensor.dimensions[1]
        with MODEL.open("rb") as stream:
            stream.seek(model.data_offset + tensor.offset)
            raw_rows = stream.read(row_source_bytes * 2)
        packed = lfm2_static_frontend.lfm2_gguf.pack_q6_k_embedding_rows(
            raw_rows, tensor.dimensions[0], 2
        )
        raw = raw_rows[row_source_bytes:]

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        expected = bytearray()
        for block_start in range(0, len(raw), 210):
            delta, scales, values = (
                lfm2_static_frontend.lfm2_gguf.decode_q6_k_block_components(
                    raw[block_start : block_start + 210]
                )
            )
            for group in range(16):
                scale = f32(delta * scales[group])
                for value in values[group * 16 : (group + 1) * 16]:
                    expected.extend(struct.pack("<f", f32(float(value) * scale)))

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "embedding.cmd.bin"
            embedding_path = case / "embedding.bin"
            expected_path = case / "embedding.expected.bin"
            runner = case / "embedding_runner"
            command_path.write_bytes(command_image)
            embedding_path.write_bytes(packed.image)
            expected_path.write_bytes(expected)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_native_embedding_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(embedding_path),
                    str(expected_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("1024/1024 outputs correct", completed.stdout)

    def test_embedding_requantize_connects_directly_to_first_norm(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        tensor = model.tensor("token_embd.weight")
        row_source_bytes = tensor.byte_count // tensor.dimensions[1]
        with MODEL.open("rb") as stream:
            stream.seek(model.data_offset + tensor.offset)
            raw_rows = stream.read(row_source_bytes * 2)
        packed = lfm2_static_frontend.lfm2_gguf.pack_q6_k_embedding_rows(
            raw_rows, tensor.dimensions[0], 2
        )

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        embedding_values: list[float] = []
        raw = raw_rows[row_source_bytes:]
        for block_start in range(0, len(raw), 210):
            delta, scales, values = (
                lfm2_static_frontend.lfm2_gguf.decode_q6_k_block_components(
                    raw[block_start : block_start + 210]
                )
            )
            for group in range(16):
                scale = f32(delta * scales[group])
                embedding_values.extend(
                    f32(float(value) * scale)
                    for value in values[group * 16 : (group + 1) * 16]
                )
        embedding_fp32 = np.asarray(embedding_values, dtype=np.float32).reshape(
            1, 1024
        )
        embedding_scale = f32(
            float(np.max(np.abs(embedding_fp32))) * 1.05 / 127.0
        )
        norm_scale = f32(0.05)

        plan = lfm2_static_frontend.build_export_plan(MODEL)
        activation_names = lfm2_static_frontend._required_activation_scale_names(
            plan
        )
        profile = {
            "format": lfm2_static_frontend.CALIBRATION_FORMAT,
            "format_version": 1,
            "model": {"source_sha256": plan["model"]["source_sha256"]},
            "calibration_tokens": [1],
            "activation_scales": {
                name: (
                    embedding_scale
                    if name == "token_embedding"
                    else norm_scale
                    if name == "layer_0_mixer_norm"
                    else 0.25
                )
                for name in activation_names
            },
            "linear_input_scales": {
                name: 0.25 for name in plan["linear_plans"]
            },
        }
        lfm2_static_frontend.apply_static_calibration_profile(plan, profile)
        document = (
            lfm2_static_frontend.build_embedding_first_norm_kernel_document(
                plan
            )
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 20)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])

        entry = plan["rmsnorm_static_parameters"]["entries"][
            "layer_0_mixer_norm"
        ]
        parameter_image = bytearray(int(entry["allocation_end"]))
        for offset, payload in (
            lfm2_static_frontend._rmsnorm_static_parameter_payloads(
                MODEL, model, plan
            )
        ):
            if offset < len(parameter_image):
                parameter_image[offset : offset + len(payload)] = payload
        norm_description = lfm2_static_frontend.build_real_rmsnorm_description(
            MODEL, plan, "layer_0_mixer_norm"
        )
        gamma = np.asarray(
            norm_description["constants"][0]["data"], dtype=np.int8
        )
        gamma_scale = np.float32(
            norm_description["metadata"]["gamma_scale"]
        )
        embedding_int8 = np.clip(
            np.rint(embedding_fp32 / np.float32(embedding_scale)), -128, 127
        ).astype(np.int8)
        real_input = embedding_int8.astype(np.float32) * np.float32(
            embedding_scale
        )
        normalized = (
            real_input
            / np.sqrt(
                np.mean(
                    real_input * real_input,
                    axis=-1,
                    keepdims=True,
                    dtype=np.float32,
                )
                + np.float32(norm_description["metadata"]["epsilon"])
            )
            * gamma.astype(np.float32)
            * gamma_scale
        )
        expected = np.clip(
            np.rint(normalized / np.float32(norm_scale)), -128, 127
        ).astype(np.int8)

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "embedding_norm.cmd.bin"
            embedding_path = case / "embedding.bin"
            parameter_path = case / "parameters.bin"
            expected_path = case / "expected.bin"
            runner = case / "embedding_norm_runner"
            command_path.write_bytes(command_image)
            embedding_path.write_bytes(packed.image)
            parameter_path.write_bytes(parameter_image)
            expected_path.write_bytes(expected.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_embedding_norm_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(embedding_path),
                    str(parameter_path),
                    str(expected_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 outputs correct commands=20 cycles=5059",
                completed.stdout,
            )

    def test_embedding_norm_connects_directly_to_first_shortconv_linear(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        embedding_tensor = model.tensor("token_embd.weight")
        row_source_bytes = (
            embedding_tensor.byte_count // embedding_tensor.dimensions[1]
        )
        with MODEL.open("rb") as stream:
            stream.seek(model.data_offset + embedding_tensor.offset)
            raw_rows = stream.read(row_source_bytes * 2)
        packed_embedding = (
            lfm2_static_frontend.lfm2_gguf.pack_q6_k_embedding_rows(
                raw_rows, embedding_tensor.dimensions[0], 2
            )
        )

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        embedding_values: list[float] = []
        embedding_raw = raw_rows[row_source_bytes:]
        for block_start in range(0, len(embedding_raw), 210):
            delta, scales, values = (
                lfm2_static_frontend.lfm2_gguf.decode_q6_k_block_components(
                    embedding_raw[block_start : block_start + 210]
                )
            )
            for group in range(16):
                scale = f32(delta * scales[group])
                embedding_values.extend(
                    f32(float(value) * scale)
                    for value in values[group * 16 : (group + 1) * 16]
                )
        embedding_fp32 = np.asarray(embedding_values, dtype=np.float32).reshape(
            1, 1024
        )
        embedding_scale = f32(
            float(np.max(np.abs(embedding_fp32))) * 1.05 / 127.0
        )
        norm_scale = f32(0.05)

        plan = lfm2_static_frontend.build_export_plan(MODEL)
        activation_names = lfm2_static_frontend._required_activation_scale_names(
            plan
        )
        linear_name = "blk.0.shortconv.in_proj.weight"
        if CALIBRATION.exists():
            profile = json.loads(CALIBRATION.read_text(encoding="utf-8"))
            embedding_scale = f32(
                profile["activation_scales"]["token_embedding"]
            )
            norm_scale = f32(
                profile["activation_scales"]["layer_0_mixer_norm"]
            )
        else:
            profile = {
                "format": lfm2_static_frontend.CALIBRATION_FORMAT,
                "format_version": 1,
                "model": {"source_sha256": plan["model"]["source_sha256"]},
                "calibration_tokens": [1],
                "activation_scales": {
                    name: (
                        embedding_scale
                        if name == "token_embedding"
                        else norm_scale
                        if name == "layer_0_mixer_norm"
                        else 0.25
                    )
                    for name in activation_names
                },
                "linear_input_scales": {
                    name: norm_scale if name == linear_name else 0.25
                    for name in plan["linear_plans"]
                },
            }
        lfm2_static_frontend.apply_static_calibration_profile(plan, profile)
        builder = lfm2_static_frontend.build_embedding_first_shortconv_in_proj_kernel_document
        document = builder(plan)
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 789)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertEqual(document["metadata"]["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])
        self.assertEqual(
            document["metadata"]["producer_scale"],
            document["metadata"]["consumer_scale"],
        )

        norm_description = lfm2_static_frontend.build_real_rmsnorm_description(
            MODEL, plan, "layer_0_mixer_norm"
        )
        gamma = np.asarray(
            norm_description["constants"][0]["data"], dtype=np.int8
        )
        gamma_scale = np.float32(
            norm_description["metadata"]["gamma_scale"]
        )
        embedding_int8 = np.clip(
            np.rint(embedding_fp32 / np.float32(embedding_scale)), -128, 127
        ).astype(np.int8)
        real_input = embedding_int8.astype(np.float32) * np.float32(
            embedding_scale
        )
        normalized = (
            real_input
            / np.sqrt(
                np.mean(
                    real_input * real_input,
                    axis=-1,
                    keepdims=True,
                    dtype=np.float32,
                )
                + np.float32(norm_description["metadata"]["epsilon"])
            )
            * gamma.astype(np.float32)
            * gamma_scale
        )
        norm_int8 = np.clip(
            np.rint(normalized / np.float32(norm_scale)), -128, 127
        ).astype(np.int8).reshape(-1)

        raw_weight = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
            MODEL, model, linear_name
        )
        packed_weight = (
            lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
                raw_weight, 1024, 3072
            )
        )
        segments = plan["linear_plans"][linear_name]["segments"]
        weight_end = max(
            segment["scale_global_byte_offset"] + segment["scale_bytes"]
            for segment in segments
        )
        weight_image = bytearray(weight_end)
        first_norm_entry = plan["rmsnorm_static_parameters"]["entries"][
            "layer_0_mixer_norm"
        ]
        first_ffn_norm_entry = plan["rmsnorm_static_parameters"]["entries"][
            "layer_0_ffn_norm"
        ]
        required_parameter_bytes = max(
            int(first_norm_entry["allocation_end"]),
            int(first_ffn_norm_entry["allocation_end"]),
        )
        if len(weight_image) < required_parameter_bytes:
            weight_image.extend(
                bytes(required_parameter_bytes - len(weight_image))
            )
        first_norm_offsets = {
            int(first_norm_entry["gamma_codes_global_byte_offset"]),
            int(first_norm_entry["qnorm_global_byte_offset"]),
            int(first_norm_entry["embedding_requant_global_byte_offset"]),
            int(first_ffn_norm_entry["gamma_codes_global_byte_offset"]),
            int(first_ffn_norm_entry["qnorm_global_byte_offset"]),
        }
        for offset, payload in (
            lfm2_static_frontend._rmsnorm_static_parameter_payloads(
                MODEL, model, plan
            )
        ):
            if offset in first_norm_offsets:
                weight_image[offset : offset + len(payload)] = payload
        for segment in segments:
            weight_source = int(segment["weight_byte_offset"])
            weight_bytes = int(segment["weight_bytes"])
            weight_destination = int(segment["weight_global_byte_offset"])
            weight_image[
                weight_destination : weight_destination + weight_bytes
            ] = packed_weight.weight_bytes[
                weight_source : weight_source + weight_bytes
            ]
            scale_source = int(segment["scale_byte_offset"])
            scale_bytes = int(segment["scale_bytes"])
            scale_destination = int(segment["scale_global_byte_offset"])
            weight_image[
                scale_destination : scale_destination + scale_bytes
            ] = lfm2_static_frontend._fold_binary32_scales(
                packed_weight.scale_bytes[
                    scale_source : scale_source + scale_bytes
                ],
                norm_scale,
            )

        expected = bytearray()
        blocks_per_column = 1024 // 32
        for column in range(3072):
            accumulator = f32(0.0)
            for block in range(blocks_per_column):
                offset = (column * blocks_per_column + block) * 18
                scale, values = (
                    lfm2_static_frontend.lfm2_gguf.decode_q4_0_block(
                        raw_weight[offset : offset + 18]
                    )
                )
                first = block * 32
                partial = sum(
                    int(norm_int8[first + lane]) * values[lane]
                    for lane in range(32)
                )
                combined_scale = f32(f32(scale) * norm_scale)
                accumulator = f32(
                    accumulator + f32(float(partial) * combined_scale)
                )
            expected.extend(struct.pack("<f", accumulator))

        core_document = (
            lfm2_static_frontend.build_embedding_first_shortconv_core_kernel_document(
                plan
            )
        )
        core_operations, core_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(core_document)
        )
        self.assertEqual(len(core_operations), 889)
        self.assertEqual(core_document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertEqual(core_document["metadata"]["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(core_document["metadata"]["runtime_cpu_vector_math"])
        self.assertEqual(
            core_document["metadata"]["shortconv_output_l1_addr"], 0x530C0
        )
        self.assertEqual(
            core_document["metadata"]["shortconv_state_l1_addr"], 0x538C0
        )
        mixer_document = (
            lfm2_static_frontend.build_embedding_first_shortconv_mixer_kernel_document(
                plan
            )
        )
        mixer_operations, mixer_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(mixer_document)
        )
        self.assertEqual(len(mixer_operations), 1155)
        self.assertEqual(mixer_document["metadata"]["runtime_cpu_bytes_per_token"], 4)
        self.assertEqual(mixer_document["metadata"]["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(mixer_document["metadata"]["runtime_cpu_vector_math"])
        self.assertEqual(
            mixer_document["metadata"]["mixer_residual_fp32_l1_addr"],
            0x5B000,
        )
        self.assertEqual(
            mixer_document["metadata"]["mixer_residual_int8_l1_addr"],
            0x07000,
        )
        ffn_norm_document = (
            lfm2_static_frontend.build_embedding_first_ffn_norm_kernel_document(
                plan
            )
        )
        ffn_norm_operations, ffn_norm_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(ffn_norm_document)
        )
        self.assertEqual(len(ffn_norm_operations), 1165)
        self.assertEqual(
            ffn_norm_document["metadata"]["runtime_cpu_bytes_per_token"], 4
        )
        self.assertEqual(
            ffn_norm_document["metadata"]["intermediate_cpu_copy_bytes"], 0
        )
        self.assertEqual(
            ffn_norm_document["metadata"]["ffn_norm_output_l1_addr"],
            0x05000,
        )
        complete_layer_document = (
            lfm2_static_frontend.build_embedding_first_complete_layer_kernel_document(
                plan
            )
        )
        complete_layer_operations, complete_layer_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(
                complete_layer_document
            )
        )
        self.assertEqual(len(complete_layer_operations), 4405)
        self.assertEqual(
            complete_layer_document["metadata"]["runtime_cpu_bytes_per_token"],
            4,
        )
        self.assertEqual(
            complete_layer_document["metadata"]["intermediate_cpu_copy_bytes"],
            0,
        )
        self.assertFalse(
            complete_layer_document["metadata"]["runtime_cpu_vector_math"]
        )
        self.assertEqual(
            complete_layer_document["metadata"]["layer_residual_fp32_l1_addr"],
            0x65000,
        )
        self.assertEqual(
            complete_layer_document["metadata"]["layer_residual_int8_l1_addr"],
            0x07000,
        )
        ffn_fragment_document = (
            lfm2_static_frontend.build_ffn_layer_kernel_document(
                plan,
                0,
                input_residual_fp32_l1_addr=0x5B000,
                input_residual_int8_l1_addr=0x07000,
                output_residual_fp32_l1_addr=0x65000,
                output_residual_int8_l1_addr=0x07000,
                restore_weight_window=True,
            )
        )
        ffn_fragment_operations, ffn_fragment_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(
                ffn_fragment_document
            )
        )
        self.assertEqual(len(ffn_fragment_operations), 3250)
        self.assertEqual(ffn_fragment_document["metadata"]["final_weight_window"], 0)
        mixer_fragment_document = (
            lfm2_static_frontend.build_shortconv_mixer_layer_kernel_document(
                plan,
                0,
                input_residual_fp32_l1_addr=0x03000,
                input_residual_int8_l1_addr=0x05000,
                output_residual_fp32_l1_addr=0x5B000,
                output_residual_int8_l1_addr=0x6B000,
                persistent_state_l1_addr=0x80000,
                restore_weight_window=True,
            )
        )
        mixer_fragment_operations, mixer_fragment_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(
                mixer_fragment_document
            )
        )
        self.assertEqual(len(mixer_fragment_operations), 1145)
        self.assertEqual(
            mixer_fragment_document["metadata"]["final_weight_window"], 0
        )
        shortconv_layer_document = (
            lfm2_static_frontend.build_shortconv_layer_kernel_document(
                plan,
                0,
                input_residual_fp32_l1_addr=0x03000,
                input_residual_int8_l1_addr=0x05000,
                output_residual_fp32_l1_addr=0x68000,
                output_residual_int8_l1_addr=0x6A000,
                persistent_state_l1_addr=0x80000,
                restore_weight_window=True,
            )
        )
        shortconv_layer_operations, shortconv_layer_command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(
                shortconv_layer_document
            )
        )
        self.assertEqual(len(shortconv_layer_operations), 4395)
        self.assertEqual(
            shortconv_layer_document["metadata"]["final_weight_window"], 0
        )

        shortconv_entry = plan["shortconv_static_parameters"]["entries"]["0"]
        allocation_end = int(shortconv_entry["allocation_end"])
        if len(weight_image) < allocation_end:
            weight_image.extend(bytes(allocation_end - len(weight_image)))
        first_shortconv_offsets = {
            int(shortconv_entry["conv_global_byte_offset"]),
            int(shortconv_entry["in_proj_requant_global_byte_offset"]),
            int(shortconv_entry["conv_requant_global_byte_offset"]),
            int(shortconv_entry["output_requant_global_byte_offset"]),
            int(
                shortconv_entry[
                    "mixer_residual_requant_global_byte_offset"
                ]
            ),
        }
        for offset, payload in (
            lfm2_static_frontend._shortconv_static_parameter_payloads(
                MODEL, model, plan
            )
        ):
            if offset in first_shortconv_offsets:
                weight_image[offset : offset + len(payload)] = payload

        in_proj_fp32 = np.frombuffer(expected, dtype="<f4").copy()

        def fp32_requant(values: np.ndarray, scale: float) -> np.ndarray:
            reciprocal = f32(1.0 / f32(scale))
            scaled = np.asarray(
                [f32(float(value) * reciprocal) for value in values],
                dtype=np.float32,
            )
            return np.clip(np.rint(scaled), -128, 127).astype(np.int8)

        projected_int8 = fp32_requant(
            in_proj_fp32, float(shortconv_entry["in_proj_output_scale"])
        )
        b_gate = projected_int8[:1024]
        c_gate = projected_int8[1024:2048]
        x_gate = projected_int8[2048:]
        input_gate = b_gate.astype(np.int32) * x_gate.astype(np.int32)
        expected_state = np.zeros((4, 3, 256), dtype="<i4")
        expected_state[:, 2, :] = input_gate.reshape(4, 256)

        raw_conv = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
            MODEL, model, "blk.0.shortconv.conv.weight"
        )
        conv_weights = np.frombuffer(raw_conv, dtype="<f4").reshape(1024, 3)
        input_gate_scale = float(
            shortconv_entry["input_gate_accumulator_scale"]
        )
        conv_fp32 = np.asarray(
            [
                f32(
                    float(input_gate[channel])
                    * f32(float(conv_weights[channel, 2]) * input_gate_scale)
                )
                for channel in range(1024)
            ],
            dtype=np.float32,
        )
        conv_int8 = fp32_requant(
            conv_fp32, float(shortconv_entry["conv_output_scale"])
        )
        output_gate = c_gate.astype(np.int32) * conv_int8.astype(np.int32)
        output_params = (
            lfm2_static_frontend.integer_requant.prepare_qrequant_parameters(
                float(shortconv_entry["output_gate_accumulator_scale"]),
                float(shortconv_entry["output_scale"]),
                0,
                "int8",
            )
        )
        expected_shortconv_output = np.asarray(
            [
                lfm2_static_frontend.integer_requant.reference_qrequant(
                    int(value), output_params
                )
                for value in output_gate
            ],
            dtype=np.int8,
        )

        out_proj_name = "blk.0.shortconv.out_proj.weight"
        raw_out_proj = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
            MODEL, model, out_proj_name
        )
        packed_out_proj = (
            lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
                raw_out_proj, 1024, 1024
            )
        )
        out_proj_segments = plan["linear_plans"][out_proj_name]["segments"]
        out_proj_weight_end = max(
            segment["scale_global_byte_offset"] + segment["scale_bytes"]
            for segment in out_proj_segments
        )
        if len(weight_image) < out_proj_weight_end:
            weight_image.extend(bytes(out_proj_weight_end - len(weight_image)))
        out_proj_input_scale = float(shortconv_entry["output_scale"])
        for segment in out_proj_segments:
            weight_source = int(segment["weight_byte_offset"])
            weight_bytes = int(segment["weight_bytes"])
            weight_destination = int(segment["weight_global_byte_offset"])
            weight_image[
                weight_destination : weight_destination + weight_bytes
            ] = packed_out_proj.weight_bytes[
                weight_source : weight_source + weight_bytes
            ]
            scale_source = int(segment["scale_byte_offset"])
            scale_bytes = int(segment["scale_bytes"])
            scale_destination = int(segment["scale_global_byte_offset"])
            weight_image[
                scale_destination : scale_destination + scale_bytes
            ] = lfm2_static_frontend._fold_binary32_scales(
                packed_out_proj.scale_bytes[
                    scale_source : scale_source + scale_bytes
                ],
                out_proj_input_scale,
            )

        expected_out_proj = np.empty(1024, dtype=np.float32)
        for column in range(1024):
            accumulator = f32(0.0)
            for block in range(blocks_per_column):
                offset = (column * blocks_per_column + block) * 18
                scale, values = (
                    lfm2_static_frontend.lfm2_gguf.decode_q4_0_block(
                        raw_out_proj[offset : offset + 18]
                    )
                )
                first = block * 32
                partial = sum(
                    int(expected_shortconv_output[first + lane])
                    * values[lane]
                    for lane in range(32)
                )
                combined_scale = f32(f32(scale) * out_proj_input_scale)
                accumulator = f32(
                    accumulator + f32(float(partial) * combined_scale)
                )
            expected_out_proj[column] = accumulator
        expected_mixer_fp32 = np.asarray(
            [
                f32(float(embedding_fp32.reshape(-1)[index]) + float(value))
                for index, value in enumerate(expected_out_proj)
            ],
            dtype="<f4",
        )
        expected_mixer_int8 = fp32_requant(
            expected_mixer_fp32,
            float(shortconv_entry["mixer_residual_output_scale"]),
        )
        ffn_norm_description = (
            lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, "layer_0_ffn_norm"
            )
        )
        ffn_gamma = np.asarray(
            ffn_norm_description["constants"][0]["data"], dtype=np.int8
        )
        ffn_input_scale = np.float32(
            ffn_norm_description["metadata"]["input_scale"]
        )
        ffn_gamma_scale = np.float32(
            ffn_norm_description["metadata"]["gamma_scale"]
        )
        ffn_output_scale = np.float32(
            ffn_norm_description["metadata"]["output_scale"]
        )
        ffn_real_input = expected_mixer_int8.astype(np.float32) * ffn_input_scale
        ffn_normalized = (
            ffn_real_input
            / np.sqrt(
                np.mean(
                    ffn_real_input * ffn_real_input,
                    dtype=np.float32,
                )
                + np.float32(ffn_norm_description["metadata"]["epsilon"])
            )
            * ffn_gamma.astype(np.float32)
            * ffn_gamma_scale
        )
        expected_ffn_norm = np.clip(
            np.rint(ffn_normalized / ffn_output_scale), -128, 127
        ).astype(np.int8)

        ffn_entry = plan["ffn_static_parameters"]["entries"]["0"]
        if len(weight_image) < int(ffn_entry["allocation_end"]):
            weight_image.extend(
                bytes(int(ffn_entry["allocation_end"]) - len(weight_image))
            )
        first_ffn_offsets = {
            int(ffn_entry[f"{name}_global_byte_offset"])
            for name in (
                "gate_requant",
                "up_requant",
                "silu",
                "multiply_requant",
                "residual_requant",
            )
        }
        for offset, payload in lfm2_static_frontend._ffn_static_parameter_payloads(
            plan
        ):
            if offset in first_ffn_offsets:
                weight_image[offset : offset + len(payload)] = payload

        def q4_linear_reference(
            tensor_name: str,
            input_values: np.ndarray,
            input_scale: float,
        ) -> np.ndarray:
            linear_plan = plan["linear_plans"][tensor_name]
            k, n = (int(value) for value in linear_plan["shape_k_n"])
            raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
                MODEL, model, tensor_name
            )
            packed = lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
                raw, k, n
            )
            linear_end = max(
                int(segment["scale_global_byte_offset"])
                + int(segment["scale_bytes"])
                for segment in linear_plan["segments"]
            )
            if len(weight_image) < linear_end:
                weight_image.extend(bytes(linear_end - len(weight_image)))
            for segment in linear_plan["segments"]:
                weight_source = int(segment["weight_byte_offset"])
                weight_bytes = int(segment["weight_bytes"])
                weight_destination = int(segment["weight_global_byte_offset"])
                weight_image[
                    weight_destination : weight_destination + weight_bytes
                ] = packed.weight_bytes[
                    weight_source : weight_source + weight_bytes
                ]
                scale_source = int(segment["scale_byte_offset"])
                scale_bytes = int(segment["scale_bytes"])
                scale_destination = int(segment["scale_global_byte_offset"])
                weight_image[
                    scale_destination : scale_destination + scale_bytes
                ] = lfm2_static_frontend._fold_binary32_scales(
                    packed.scale_bytes[scale_source : scale_source + scale_bytes],
                    input_scale,
                )

            blocks = k // 32
            record_type = np.dtype(
                [("scale", "<f2"), ("packed", "u1", (16,))]
            )
            records = np.frombuffer(raw, dtype=record_type).reshape(n, blocks)
            packed_codes = records["packed"]
            codes = np.concatenate(
                (packed_codes & 0x0F, packed_codes >> 4), axis=2
            ).astype(np.int16)
            codes -= 8
            inputs = np.asarray(input_values, dtype=np.int16).reshape(blocks, 32)
            partials = np.sum(
                codes * inputs[np.newaxis, :, :], axis=2, dtype=np.int32
            )
            scales = records["scale"].astype(np.float32)
            combined_scales = np.float32(
                scales * np.float32(input_scale)
            )
            accumulator = np.zeros(n, dtype=np.float32)
            for block in range(blocks):
                term = np.float32(
                    partials[:, block].astype(np.float32)
                    * combined_scales[:, block]
                )
                accumulator = np.float32(accumulator + term)
            return accumulator

        expected_gate_fp32 = q4_linear_reference(
            "blk.0.ffn_gate.weight",
            expected_ffn_norm,
            float(ffn_entry["norm_output_scale"]),
        )
        expected_gate_int8 = fp32_requant(
            expected_gate_fp32, float(ffn_entry["gate_output_scale"])
        )
        gate_real = np.float32(
            expected_gate_int8.astype(np.float32)
            * np.float32(ffn_entry["gate_output_scale"])
        )
        silu_real = np.float32(
            gate_real
            / np.float32(1.0 + np.exp(-gate_real.astype(np.float64)))
        )
        expected_silu_int8 = np.clip(
            np.rint(silu_real / np.float32(ffn_entry["silu_output_scale"])),
            -128,
            127,
        ).astype(np.int8)
        expected_up_fp32 = q4_linear_reference(
            "blk.0.ffn_up.weight",
            expected_ffn_norm,
            float(ffn_entry["norm_output_scale"]),
        )
        expected_up_int8 = fp32_requant(
            expected_up_fp32, float(ffn_entry["up_output_scale"])
        )
        product_i32 = (
            expected_silu_int8.astype(np.int32)
            * expected_up_int8.astype(np.int32)
        )
        product_params = (
            lfm2_static_frontend.integer_requant.prepare_qrequant_parameters(
                float(ffn_entry["product_accumulator_scale"]),
                float(ffn_entry["multiply_output_scale"]),
                0,
                "int8",
            )
        )
        expected_product_int8 = np.asarray(
            [
                lfm2_static_frontend.integer_requant.reference_qrequant(
                    int(value), product_params
                )
                for value in product_i32
            ],
            dtype=np.int8,
        )
        expected_down_fp32 = q4_linear_reference(
            "blk.0.ffn_down.weight",
            expected_product_int8,
            float(ffn_entry["multiply_output_scale"]),
        )
        expected_layer_fp32 = np.asarray(
            [
                f32(float(expected_mixer_fp32[index]) + float(value))
                for index, value in enumerate(expected_down_fp32)
            ],
            dtype="<f4",
        )
        expected_layer_int8 = fp32_requant(
            expected_layer_fp32, float(ffn_entry["residual_output_scale"])
        )

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            exported_command_path = case / "first_layer_entry.cmd.bin"
            writer = lfm2_static_frontend.write_embedding_first_shortconv_in_proj_image
            artifact = writer(plan, exported_command_path)
            self.assertEqual(artifact["commands"], 789)
            self.assertEqual(artifact["bytes"], 789 * 16)
            self.assertEqual(exported_command_path.read_bytes(), command_image)
            self.assertTrue(
                plan["capability_gates"]["first_layer_entry_program_emitted"]
            )
            exported_core_path = case / "first_shortconv_core.cmd.bin"
            core_artifact = (
                lfm2_static_frontend.write_embedding_first_shortconv_core_image(
                    plan, exported_core_path
                )
            )
            self.assertEqual(core_artifact["commands"], 889)
            self.assertEqual(core_artifact["bytes"], 889 * 16)
            self.assertEqual(exported_core_path.read_bytes(), core_command_image)
            self.assertTrue(
                plan["capability_gates"]["first_shortconv_core_program_emitted"]
            )
            exported_mixer_path = case / "first_shortconv_mixer.cmd.bin"
            mixer_artifact = (
                lfm2_static_frontend.write_embedding_first_shortconv_mixer_image(
                    plan, exported_mixer_path
                )
            )
            self.assertEqual(mixer_artifact["commands"], 1155)
            self.assertEqual(mixer_artifact["bytes"], 1155 * 16)
            self.assertEqual(
                exported_mixer_path.read_bytes(), mixer_command_image
            )
            self.assertTrue(
                plan["capability_gates"][
                    "first_shortconv_mixer_program_emitted"
                ]
            )
            exported_ffn_norm_path = case / "first_ffn_norm.cmd.bin"
            ffn_norm_artifact = (
                lfm2_static_frontend.write_embedding_first_ffn_norm_image(
                    plan, exported_ffn_norm_path
                )
            )
            self.assertEqual(ffn_norm_artifact["commands"], 1165)
            self.assertEqual(ffn_norm_artifact["bytes"], 1165 * 16)
            self.assertEqual(
                exported_ffn_norm_path.read_bytes(), ffn_norm_command_image
            )
            self.assertTrue(
                plan["capability_gates"]["first_ffn_norm_program_emitted"]
            )
            exported_complete_layer_path = case / "first_complete_layer.cmd.bin"
            complete_layer_artifact = (
                lfm2_static_frontend.write_embedding_first_complete_layer_image(
                    plan, exported_complete_layer_path
                )
            )
            self.assertEqual(complete_layer_artifact["commands"], 4405)
            self.assertEqual(complete_layer_artifact["bytes"], 4405 * 16)
            self.assertEqual(
                exported_complete_layer_path.read_bytes(),
                complete_layer_command_image,
            )
            self.assertTrue(
                plan["capability_gates"]["first_complete_layer_program_emitted"]
            )
            command_path = case / "embedding_norm_linear.cmd.bin"
            embedding_path = case / "embedding.bin"
            weight_path = case / "weights.bin"
            expected_path = case / "expected.bin"
            runner = case / "embedding_norm_linear_runner"
            command_path.write_bytes(command_image)
            embedding_path.write_bytes(packed_embedding.image)
            weight_path.write_bytes(weight_image)
            expected_path.write_bytes(expected)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_embedding_norm_linear_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(embedding_path),
                    str(weight_path),
                    str(expected_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "3072/3072 outputs correct commands=789 cycles=746569 "
                "max_error=0",
                completed.stdout,
            )

            core_command_path = case / "first_shortconv_core.cmd.bin"
            core_expected_output_path = case / "first_shortconv_output.bin"
            core_expected_state_path = case / "first_shortconv_state.bin"
            core_runner = case / "first_shortconv_core_runner"
            core_command_path.write_bytes(core_command_image)
            core_expected_output_path.write_bytes(
                expected_shortconv_output.tobytes()
            )
            core_expected_state_path.write_bytes(expected_state.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_first_shortconv_core_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(core_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            core_completed = subprocess.run(
                [
                    str(core_runner),
                    str(core_command_path),
                    str(embedding_path),
                    str(weight_path),
                    str(core_expected_output_path),
                    str(core_expected_state_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 outputs and 3072/3072 state words correct "
                "commands=889 cycles=762775",
                core_completed.stdout,
            )

            mixer_command_path = case / "first_mixer.cmd.bin"
            mixer_expected_fp32_path = case / "first_mixer_fp32.bin"
            mixer_expected_int8_path = case / "first_mixer_int8.bin"
            mixer_runner = case / "first_mixer_runner"
            mixer_command_path.write_bytes(mixer_command_image)
            mixer_expected_fp32_path.write_bytes(expected_mixer_fp32.tobytes())
            mixer_expected_int8_path.write_bytes(expected_mixer_int8.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_first_mixer_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(mixer_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            mixer_completed = subprocess.run(
                [
                    str(mixer_runner),
                    str(mixer_command_path),
                    str(embedding_path),
                    str(weight_path),
                    str(mixer_expected_fp32_path),
                    str(mixer_expected_int8_path),
                    str(core_expected_state_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 FP32 and INT8 outputs plus 3072/3072 state "
                "words correct commands=1155 cycles=1010582",
                mixer_completed.stdout,
            )

            ffn_norm_command_path = case / "first_ffn_norm.cmd.bin"
            ffn_norm_expected_path = case / "first_ffn_norm_expected.bin"
            ffn_norm_runner = case / "first_ffn_norm_runner"
            ffn_norm_command_path.write_bytes(ffn_norm_command_image)
            ffn_norm_expected_path.write_bytes(expected_ffn_norm.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_first_ffn_norm_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(ffn_norm_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            ffn_norm_completed = subprocess.run(
                [
                    str(ffn_norm_runner),
                    str(ffn_norm_command_path),
                    str(embedding_path),
                    str(weight_path),
                    str(mixer_expected_fp32_path),
                    str(ffn_norm_expected_path),
                    str(core_expected_state_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 mixer FP32 and Norm INT8 outputs plus 3072/3072 "
                "state words correct commands=1165 cycles=1012798",
                ffn_norm_completed.stdout,
            )

            complete_layer_command_path = case / "first_complete_layer.cmd.bin"
            complete_layer_expected_fp32_path = case / "first_layer_fp32.bin"
            complete_layer_expected_int8_path = case / "first_layer_int8.bin"
            complete_layer_runner = case / "first_complete_layer_runner"
            complete_layer_command_path.write_bytes(complete_layer_command_image)
            complete_layer_expected_fp32_path.write_bytes(
                expected_layer_fp32.tobytes()
            )
            complete_layer_expected_int8_path.write_bytes(
                expected_layer_int8.tobytes()
            )
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_first_complete_layer_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(complete_layer_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            complete_layer_completed = subprocess.run(
                [
                    str(complete_layer_runner),
                    str(complete_layer_command_path),
                    str(embedding_path),
                    str(weight_path),
                    str(complete_layer_expected_fp32_path),
                    str(complete_layer_expected_int8_path),
                    str(core_expected_state_path),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 FP32 and INT8 outputs plus 3072/3072 state words "
                "correct commands=4405 cycles=4346903",
                complete_layer_completed.stdout,
            )

            mixer_fragment_command_path = case / "shortconv_mixer_fragment.cmd.bin"
            mixer_fragment_input_fp32_path = case / "mixer_input_fp32.bin"
            mixer_fragment_input_int8_path = case / "mixer_input_int8.bin"
            mixer_fragment_runner = case / "shortconv_mixer_fragment_runner"
            mixer_fragment_command_path.write_bytes(mixer_fragment_command_image)
            mixer_fragment_input_fp32_path.write_bytes(embedding_fp32.tobytes())
            mixer_fragment_input_int8_path.write_bytes(embedding_int8.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_shortconv_mixer_layer_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(mixer_fragment_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            mixer_fragment_completed = subprocess.run(
                [
                    str(mixer_fragment_runner),
                    str(mixer_fragment_command_path),
                    str(weight_path),
                    str(mixer_fragment_input_fp32_path),
                    str(mixer_fragment_input_int8_path),
                    str(mixer_expected_fp32_path),
                    str(mixer_expected_int8_path),
                    str(core_expected_state_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 FP32 and INT8 outputs plus 3072/3072 state words "
                "correct commands=1145 cycles=1007739",
                mixer_fragment_completed.stdout,
            )

            ffn_fragment_command_path = case / "ffn_layer_fragment.cmd.bin"
            ffn_fragment_input_fp32_path = case / "ffn_input_fp32.bin"
            ffn_fragment_input_int8_path = case / "ffn_input_int8.bin"
            ffn_fragment_runner = case / "ffn_layer_fragment_runner"
            ffn_fragment_command_path.write_bytes(ffn_fragment_command_image)
            ffn_fragment_input_fp32_path.write_bytes(
                expected_mixer_fp32.tobytes()
            )
            ffn_fragment_input_int8_path.write_bytes(
                expected_mixer_int8.tobytes()
            )
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_ffn_layer_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(ffn_fragment_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            ffn_fragment_completed = subprocess.run(
                [
                    str(ffn_fragment_runner),
                    str(ffn_fragment_command_path),
                    str(weight_path),
                    str(ffn_fragment_input_fp32_path),
                    str(ffn_fragment_input_int8_path),
                    str(complete_layer_expected_fp32_path),
                    str(complete_layer_expected_int8_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 FP32 and INT8 outputs correct commands=3250 "
                "cycles=3336321",
                ffn_fragment_completed.stdout,
            )

            shortconv_layer_command_path = case / "shortconv_layer.cmd.bin"
            shortconv_layer_runner = case / "shortconv_layer_runner"
            shortconv_layer_command_path.write_bytes(shortconv_layer_command_image)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_shortconv_layer_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(shortconv_layer_runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            shortconv_layer_completed = subprocess.run(
                [
                    str(shortconv_layer_runner),
                    str(shortconv_layer_command_path),
                    str(weight_path),
                    str(mixer_fragment_input_fp32_path),
                    str(mixer_fragment_input_int8_path),
                    str(complete_layer_expected_fp32_path),
                    str(complete_layer_expected_int8_path),
                    str(core_expected_state_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "1024/1024 FP32 and INT8 outputs plus 3072/3072 state words "
                "correct commands=4395 cycles=4344060",
                shortconv_layer_completed.stdout,
            )

    def test_real_q4_linear_kernel_matches_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        plan = lfm2_static_frontend.build_export_plan(MODEL)
        name = "blk.0.shortconv.in_proj.weight"
        document = lfm2_static_frontend.build_native_linear_kernel_document(
            plan, name
        )
        _operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
            MODEL, model, name
        )
        packed = lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
            raw, 1024, 3072
        )
        segments = plan["linear_plans"][name]["segments"]
        weight_end = max(
            segment["scale_global_byte_offset"] + segment["scale_bytes"]
            for segment in segments
        )
        weight_image = bytearray((weight_end + 7) & ~7)
        for segment in segments:
            weight_source = segment["weight_byte_offset"]
            weight_bytes = segment["weight_bytes"]
            weight_destination = segment["weight_global_byte_offset"]
            weight_image[
                weight_destination : weight_destination + weight_bytes
            ] = packed.weight_bytes[
                weight_source : weight_source + weight_bytes
            ]
            scale_source = segment["scale_byte_offset"]
            scale_bytes = segment["scale_bytes"]
            scale_destination = segment["scale_global_byte_offset"]
            weight_image[
                scale_destination : scale_destination + scale_bytes
            ] = packed.scale_bytes[scale_source : scale_source + scale_bytes]

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        expected = bytearray()
        blocks_per_column = 1024 // 32
        for column in range(3072):
            accumulator = f32(0.0)
            for block in range(blocks_per_column):
                offset = (column * blocks_per_column + block) * 18
                scale, values = (
                    lfm2_static_frontend.lfm2_gguf.decode_q4_0_block(
                        raw[offset : offset + 18]
                    )
                )
                product = f32(float(sum(values)) * f32(scale))
                accumulator = f32(accumulator + product)
            expected.extend(struct.pack("<f", accumulator))

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "linear.cmd.bin"
            weight_path = case / "linear.weights.bin"
            expected_path = case / "linear.expected.bin"
            runner = case / "linear_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            expected_path.write_bytes(expected)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_native_linear_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner), str(command_path), str(weight_path), str(expected_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("3072/3072 outputs correct", completed.stdout)

    def test_real_q4_and_q6_linear_kernels_assemble_to_cmd128(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL)
        cases = (
            ("blk.0.shortconv.in_proj.weight", 769, 0),
            ("token_embd.weight", 20_488, 7),
        )
        for name, expected_commands, expected_windows in cases:
            document = lfm2_static_frontend.build_native_linear_kernel_document(
                plan, name
            )
            operations, command_image = (
                lfm2_static_frontend.npu_assembler.compile_document(document)
            )
            self.assertEqual(len(operations), expected_commands)
            self.assertEqual(len(command_image), expected_commands * 16)
            self.assertEqual(
                sum(
                    operation.engine == "control"
                    and operation.engine_opcode == 0x05
                    for operation in operations
                ),
                expected_windows,
            )
            self.assertEqual(document["metadata"]["final_weight_window"], 0)

    def test_native_linear_l1_addresses_are_compiler_selected(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        name = "blk.2.attn_q.weight"
        document = lfm2_static_frontend.build_native_linear_kernel_document(
            plan,
            name,
            activation_l1_addr=0x08000,
            accumulator_l1_addr=0x50000,
        )
        matrix = next(
            operation
            for operation in document["operations"]
            if operation["opcode"] == "DIRECT_GEMM"
        )
        reduction = next(
            operation
            for operation in document["operations"]
            if operation["opcode"] == "FP32_REDUCE_MAC"
        )
        self.assertEqual(
            matrix["fields"]["common"]["src0"]["addr"], 0x08000
        )
        self.assertEqual(
            reduction["fields"]["common"]["dst"]["addr"], 0x50000
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(command_image), len(operations) * 16)
        with self.assertRaisesRegex(
            lfm2_static_frontend.LFM2FrontendError,
            "activation.*weight.*overlap",
        ):
            lfm2_static_frontend.build_native_linear_kernel_document(
                plan, name, activation_l1_addr=0x10000
            )
        with self.assertRaisesRegex(
            lfm2_static_frontend.LFM2FrontendError,
            "accumulator L1 range exceeds",
        ):
            lfm2_static_frontend.build_native_linear_kernel_document(
                plan, name, accumulator_l1_addr=0xFFFF0
            )

    def test_all_real_linears_form_one_sequencer_program(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        document = (
            lfm2_static_frontend.build_linear_backbone_kernel_document(plan)
        )
        self.assertEqual(document["metadata"]["linear_invocations"], 93)
        self.assertEqual(document["metadata"]["command_count"], 83_565)
        self.assertFalse(document["metadata"]["whole_token_executable"])
        self.assertEqual(document["operations"][0]["command_id"], 0)
        self.assertEqual(document["operations"][1024]["command_id"], 0)
        self.assertEqual(
            sum(
                operation["engine"] == "control"
                and operation["opcode"] == "SET_WEIGHT_WINDOW"
                for operation in document["operations"]
            ),
            16,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "lfm2.linear_backbone.cmd.bin"
            artifact = lfm2_static_frontend.write_linear_backbone_image(
                plan, output
            )
            self.assertEqual(artifact["commands"], 83_565)
            self.assertEqual(artifact["bytes"], 1_337_040)
            self.assertEqual(artifact["weight_window_commands"], 16)
            self.assertEqual(
                artifact["sha256"],
                "b5afb2ec144fbe053ff216a066a80f1ec37db190d2df99e366161e31ba173676",
            )
            self.assertEqual(output.stat().st_size, artifact["bytes"])
            self.assertTrue(
                plan["capability_gates"]["linear_backbone_program_emitted"]
            )
            self.assertFalse(
                plan["capability_gates"]["whole_model_npu_program_emitted"]
            )

    def test_real_checkpoint_exports_complete_static_topology(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=4096
        )
        self.assertEqual(
            plan["model"]["source_sha256"],
            "3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d",
        )
        self.assertEqual(plan["model"]["tensor_count"], 148)
        self.assertEqual(plan["model"]["layers"], 16)
        self.assertEqual(
            [layer["kind"] for layer in plan["layers"]],
            [
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
                "attention",
                "shortconv",
            ],
        )
        totals = plan["totals"]
        self.assertEqual(totals["linear_tensors"], 93)
        self.assertEqual(totals["linear_mac"], 354_418_688)
        self.assertEqual(totals["matrix_commands"], 19_072)
        self.assertEqual(totals["reduce_commands"], 26_240)
        self.assertEqual(totals["linear_program_commands_min"], 83_456)
        self.assertEqual(totals["source_parameter_bytes"], 216_923_136)
        self.assertEqual(totals["export_parameter_bytes"], 263_715_840)
        self.assertEqual(totals["external_weight_image_bytes"], 265_502_720)
        self.assertEqual(totals["external_embedding_image_bytes"], 134_217_728)
        self.assertEqual(totals["external_weight_layout_span_bytes"], 263_795_712)
        self.assertEqual(totals["weight_window_count"], 16)
        self.assertEqual(totals["weight_binding_alignment"], 32_768)
        self.assertEqual(
            totals["linear_weight_window_switches_including_restore"], 16
        )
        self.assertEqual(totals["weight_scale_cross_window_segments"], 0)

        embedding = plan["embedding_lookup"]
        self.assertEqual(embedding["record_bytes"], 2_048)
        self.assertEqual(embedding["image_bytes"], 134_217_728)
        self.assertEqual(embedding["runtime_cpu_bytes_per_token"], 4)
        self.assertFalse(embedding["runtime_cpu_vector_math"])

        for linear in plan["linear_plans"].values():
            for segment in linear["segments"]:
                for kind in ("weight", "scale"):
                    offset = segment[f"{kind}_window_byte_offset"]
                    byte_count = segment[f"{kind}_bytes"]
                    self.assertLess(offset + byte_count, (1 << 24) + 1)
                    self.assertEqual(
                        segment[f"{kind}_global_byte_offset"] // (1 << 24),
                        segment[f"{kind}_window"],
                    )
                self.assertEqual(
                    segment["weight_window"], segment["scale_window"]
                )

        state = plan["persistent_state"]
        self.assertEqual(state["shortconv_layers"], 10)
        self.assertEqual(state["attention_layers"], 6)
        self.assertEqual(state["shortconv_bytes"], 122_880)
        self.assertEqual(state["kv_bytes"], 25_165_824)
        self.assertEqual(state["total_bytes"], 25_288_704)
        kv_layout = plan["kv_cache_layout"]
        self.assertEqual(kv_layout["required_address_windows"], 2)
        self.assertEqual(kv_layout["allocated_bytes"], 25_165_824)
        self.assertEqual(len(kv_layout["entries"]), 12)
        self.assertTrue(kv_layout["scatter_kernel_available"])
        self.assertTrue(kv_layout["instruction_level_window_rebase"])
        self.assertTrue(plan["capability_gates"]["kv_scatter_kernel_available"])
        self.assertEqual(
            [
                next(
                    operation["lowering_status"]
                    for operation in layer["operations"]
                    if operation["operator"] == "DMAKVAppend"
                )
                for layer in plan["layers"]
                if layer["kind"] == "attention"
            ],
            [
                "executable_cmd128_kernel_available",
                "executable_cmd128_kernel_available",
                "executable_cmd128_kernel_available",
                "executable_cmd128_kernel_available",
                "executable_cmd128_kernel_available",
                "executable_cmd128_kernel_available",
            ],
        )

        gates = plan["capability_gates"]
        self.assertTrue(gates["whole_model_topology_exported"])
        self.assertTrue(gates["native_linear_schedules_exported"])
        self.assertTrue(gates["instruction_level_address_rebase_available"])
        self.assertTrue(gates["instruction_level_kv_rebase_available"])
        self.assertTrue(gates["static_weight_window_layout_available"])
        self.assertTrue(gates["native_embedding_kernel_available"])
        self.assertFalse(gates["linear_backbone_program_emitted"])
        self.assertFalse(gates["whole_model_npu_program_emitted"])
        self.assertFalse(gates["one_token_cmodel_validated"])

        streaming = plan["streaming_output"]
        self.assertTrue(streaming["required"])
        self.assertEqual(streaming["maximum_buffered_generated_tokens"], 1)
        self.assertFalse(streaming["history_redecode"])
        self.assertEqual(streaming["terminal_token_ids"], [7])
        self.assertEqual(streaming["tokenizer"]["vocab_size"], 65_536)

        conv = next(
            operation
            for operation in plan["layers"][0]["operations"]
            if operation["operator"] == "FP32ReduceMac"
        )
        self.assertEqual(
            conv["weights"], ["blk.0.shortconv.conv.weight"]
        )

    def test_2k_context_emits_static_kv_scatter_kernels(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(
            MODEL, context_length=2048
        )
        layout = plan["kv_cache_layout"]
        self.assertEqual(layout["required_address_windows"], 1)
        self.assertEqual(layout["allocated_bytes"], 12_582_912)
        self.assertTrue(layout["scatter_kernel_available"])
        self.assertTrue(plan["capability_gates"]["kv_scatter_kernel_available"])
        self.assertEqual(
            [entry["global_byte_offset"] for entry in layout["entries"]],
            [index * 1_048_576 for index in range(12)],
        )

        for layer in (2, 5, 8, 10, 12, 14):
            document = lfm2_static_frontend.build_kv_scatter_kernel_document(
                plan, layer
            )
            operations, image = (
                lfm2_static_frontend.npu_assembler.compile_document(document)
            )
            self.assertEqual(len(operations), 2)
            self.assertEqual(len(image), 32)
            self.assertEqual(
                [operation.engine_opcode for operation in operations],
                [0x29, 0x29],
            )
            self.assertTrue(all(operation.opcode == 45 for operation in operations))
            self.assertEqual(
                [(operation.payload >> 12) & 0xFF for operation in operations],
                [0, 0],
            )
            self.assertEqual(
                [(operation.payload & 0xFFF) + 1 for operation in operations],
                [512, 512],
            )

        four_k = lfm2_static_frontend.build_kv_scatter_kernel_document(
            lfm2_static_frontend.build_export_plan(
                MODEL, context_length=4096
            ),
            12,
        )
        operations, image = lfm2_static_frontend.npu_assembler.compile_document(
            four_k
        )
        self.assertEqual(len(image), 64)
        self.assertEqual([operation.opcode for operation in operations],
                         [46, 45, 45, 46])
        self.assertEqual([operation.engine_opcode for operation in operations],
                         [0x06, 0x29, 0x29, 0x06])
        self.assertEqual(four_k["metadata"]["final_kv_window"], 0)

    def test_kv_scatter_window_rebase_matches_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            runner = case / "kv_scatter_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_kv_scatter_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for context_length, layer in ((2048, 2), (4096, 12)):
                plan = lfm2_static_frontend.build_export_plan(
                    MODEL, context_length=context_length
                )
                document = (
                    lfm2_static_frontend.build_kv_scatter_kernel_document(
                        plan, layer
                    )
                )
                _operations, command_image = (
                    lfm2_static_frontend.npu_assembler.compile_document(
                        document
                    )
                )
                entries = {
                    entry["cache_kind"]: entry
                    for entry in plan["kv_cache_layout"]["entries"]
                    if entry["layer"] == layer
                }
                command_path = case / f"kv_scatter_{context_length}.cmd.bin"
                command_path.write_bytes(command_image)
                completed = subprocess.run(
                    [
                        str(runner),
                        str(command_path),
                        str(plan["kv_cache_layout"]["allocated_bytes"]),
                        str(entries["key"]["global_byte_offset"]),
                        str(entries["value"]["global_byte_offset"]),
                        "37",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn(
                    "1024/1024 bytes correct", completed.stdout
                )

    def test_cli_writes_machine_readable_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "lfm2.plan.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tvm_backend" / "lfm2_static_frontend.py"),
                    str(MODEL),
                    str(output),
                    "--context-length",
                    "2048",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("layers=16", completed.stdout)
            plan = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(plan["target"]["context_length"], 2048)
            self.assertEqual(plan["persistent_state"]["kv_bytes"], 12_582_912)
            token_path = output.with_suffix(".tokenizer.bin")
            token_image = token_path.read_bytes()
            self.assertEqual(
                token_image[:8], lfm2_static_frontend.TOKENIZER_MAGIC
            )
            self.assertEqual(
                len(token_image),
                plan["streaming_output"]["tokenizer"]["image_bytes"],
            )
            self.assertEqual(
                plan["streaming_output"]["tokenizer_artifact"],
                token_path.name,
            )
            self.assertTrue(
                (Path(directory) / "lfm2_350m_decode_token_stream.c").is_file()
            )

            c_compiler = shutil.which("cc")
            if c_compiler is None:
                return
            runner_source = Path(directory) / "stream_runner.c"
            runner_source.write_text(
                r'''#include "lfm2_350m_decode_token_stream.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t index;
    uint8_t output[16];
    uint32_t output_bytes;
} state_t;

static int32_t run_token(void *opaque, uint32_t input, uint32_t *output)
{
    static const uint32_t sequence[] = {11754u, 6400u, 7u};
    state_t *state = (state_t *)opaque;
    (void)input;
    if (state->index >= 3u) return -20;
    if ((state->index == 1u && state->output_bytes != 3u) ||
        (state->index == 2u && state->output_bytes != 6u)) return -21;
    *output = sequence[state->index++];
    return 0;
}

static int32_t write_byte(void *opaque, uint8_t value)
{
    state_t *state = (state_t *)opaque;
    if (state->output_bytes >= sizeof(state->output)) return -1;
    state->output[state->output_bytes++] = value;
    return 0;
}

int main(int argc, char **argv)
{
    FILE *stream;
    long size;
    uint8_t *image;
    uint32_t generated = 0;
    state_t state = {0};
    int32_t result;
    static const uint8_t expected[] = {0xe4u, 0xbdu, 0xa0u,
                                      0xe5u, 0xa5u, 0xbdu};
    if (argc != 2) return 1;
    stream = fopen(argv[1], "rb");
    if (stream == NULL || fseek(stream, 0, SEEK_END) != 0) return 2;
    size = ftell(stream);
    if (size <= 0 || fseek(stream, 0, SEEK_SET) != 0) return 3;
    image = (uint8_t *)malloc((size_t)size);
    if (image == NULL || fread(image, 1, (size_t)size, stream) != (size_t)size)
        return 4;
    fclose(stream);
    result = lfm2_350m_decode_generate_stream(
        &state, run_token, image, (size_t)size, &state, write_byte,
        1u, 8u, &generated);
    free(image);
    if (result != 0 || generated != 2u || state.index != 3u ||
        state.output_bytes != sizeof(expected) ||
        memcmp(state.output, expected, sizeof(expected)) != 0) return 5;
    puts("LFM2 tokens streamed before EOS");
    return 0;
}
''',
                encoding="ascii",
            )
            runner = Path(directory) / "stream_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    directory,
                    str(runner_source),
                    str(Path(directory) / "lfm2_350m_decode_token_stream.c"),
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            streamed = subprocess.run(
                [str(runner), str(token_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("tokens streamed before EOS", streamed.stdout)

    def test_real_attention_front_matches_cmodel_and_appends_kv(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        layer_index = 2
        position = 11
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=2048)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = lfm2_static_frontend.build_attention_front_kernel_document(
            plan,
            layer_index,
            input_residual_int8_l1_addr=(
                lfm2_static_frontend.LAYER_RESIDUAL_INT8_A_L1
            ),
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 575)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 0)
        self.assertEqual(
            document["metadata"]["shared_runtime_position_bytes_per_token"], 4
        )
        self.assertFalse(document["metadata"]["runtime_trigonometry"])
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])
        for candidate in (2, 5, 8, 10, 12, 14):
            candidate_document = (
                lfm2_static_frontend.build_attention_front_kernel_document(
                    plan,
                    candidate,
                    input_residual_int8_l1_addr=(
                        lfm2_static_frontend.LAYER_RESIDUAL_INT8_A_L1
                    ),
                )
            )
            candidate_operations, _ = (
                lfm2_static_frontend.npu_assembler.compile_document(
                    candidate_document
                )
            )
            self.assertEqual(len(candidate_operations), 575)

        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        attention_entry = plan["attention_static_parameters"]["entries"]["2"]
        input_scale = float(
            plan["calibration"]["activation_scales"][
                "layer_1_ffn_residual"
            ]
        )
        mixer_scale = float(attention_entry["mixer_norm_output_scale"])
        input_int8 = np.asarray(
            [((index * 29 + 17) % 255) - 127 for index in range(1024)],
            dtype=np.int8,
        )

        def f32(value: float) -> float:
            return struct.unpack("<f", struct.pack("<f", value))[0]

        def quantized_norm(
            values: np.ndarray, operation_name: str, rows: int
        ) -> np.ndarray:
            description = lfm2_static_frontend.build_real_rmsnorm_description(
                MODEL, plan, operation_name
            )
            gamma = np.asarray(
                description["constants"][0]["data"], dtype=np.int8
            )
            metadata = description["metadata"]
            shaped = values.reshape(rows, -1).astype(np.float32)
            real = np.float32(shaped * np.float32(metadata["input_scale"]))
            variance = np.mean(
                np.float32(real * real), axis=-1, keepdims=True, dtype=np.float32
            )
            normalized = np.float32(
                real
                / np.sqrt(
                    np.float32(variance + np.float32(metadata["epsilon"])),
                    dtype=np.float32,
                )
            )
            normalized = np.float32(
                normalized
                * gamma.reshape(1, -1).astype(np.float32)
                * np.float32(metadata["gamma_scale"])
            )
            return np.clip(
                np.rint(
                    normalized / np.float32(metadata["output_scale"])
                ),
                -128,
                127,
            ).astype(np.int8).reshape(-1)

        mixer_norm = quantized_norm(input_int8, "layer_2_mixer_norm", 1)

        def q4_linear_reference(name: str, values: np.ndarray) -> np.ndarray:
            tensor = model.tensor(name)
            k, n = tensor.dimensions
            raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
                MODEL, model, name
            )
            blocks = k // 32
            record_type = np.dtype(
                [("scale", "<f2"), ("packed", "u1", (16,))]
            )
            records = np.frombuffer(raw, dtype=record_type).reshape(n, blocks)
            packed = records["packed"]
            codes = np.concatenate((packed & 0x0F, packed >> 4), axis=2).astype(
                np.int16
            )
            codes -= 8
            source = values.astype(np.int16).reshape(blocks, 32)
            partials = np.sum(
                codes * source[np.newaxis, :, :], axis=2, dtype=np.int32
            )
            scales = np.float32(
                records["scale"].astype(np.float32) * np.float32(mixer_scale)
            )
            accumulator = np.zeros(n, dtype=np.float32)
            for block in range(blocks):
                accumulator = np.float32(
                    accumulator
                    + np.float32(partials[:, block].astype(np.float32) * scales[:, block])
                )
            return accumulator

        def fp32_requant(values: np.ndarray, scale: float) -> np.ndarray:
            return np.clip(
                np.rint(values / np.float32(scale)), -128, 127
            ).astype(np.int8)

        query_raw = fp32_requant(
            q4_linear_reference("blk.2.attn_q.weight", mixer_norm),
            float(attention_entry["query_projection_scale"]),
        )
        key_raw = fp32_requant(
            q4_linear_reference("blk.2.attn_k.weight", mixer_norm),
            float(attention_entry["key_projection_scale"]),
        )
        expected_value = fp32_requant(
            q4_linear_reference("blk.2.attn_v.weight", mixer_norm),
            float(attention_entry["value_projection_scale"]),
        )
        query_norm = quantized_norm(query_raw, "layer_2_query_norm", 16)
        key_norm = quantized_norm(key_raw, "layer_2_key_norm", 8)

        def rope(values: np.ndarray, kind: str, rows: int) -> np.ndarray:
            record = lfm2_static_frontend.build_rotary_coefficient_record(
                plan, layer_index, kind, position
            )
            coefficients = np.frombuffer(record, dtype="<i2").astype(np.int64)
            cosine = coefficients[:32]
            sine = coefficients[32:]

            def round_q15(value: int) -> int:
                magnitude = abs(value)
                quotient = magnitude >> 15
                remainder = magnitude & 0x7FFF
                if remainder > 0x4000 or (
                    remainder == 0x4000 and quotient & 1
                ):
                    quotient += 1
                return -quotient if value < 0 else quotient

            source = values.reshape(rows, 64).astype(np.int64)
            result = np.empty_like(source)
            for row in range(rows):
                for pair in range(32):
                    x0 = int(source[row, pair])
                    x1 = int(source[row, pair + 32])
                    result[row, pair] = max(
                        -32768,
                        min(
                            32767,
                            round_q15(x0 * int(cosine[pair]) - x1 * int(sine[pair])),
                        ),
                    )
                    result[row, pair + 32] = max(
                        -32768,
                        min(
                            32767,
                            round_q15(x1 * int(cosine[pair]) + x0 * int(sine[pair])),
                        ),
                    )
            return np.clip(result, -128, 127).astype(np.int8).reshape(-1)

        expected_query = rope(query_norm, "query", 16)
        expected_key = rope(key_norm, "key", 8)

        required_end = 0
        linear_names = (
            "blk.2.attn_q.weight",
            "blk.2.attn_k.weight",
            "blk.2.attn_v.weight",
        )
        for name in linear_names:
            for segment in plan["linear_plans"][name]["segments"]:
                required_end = max(
                    required_end,
                    int(segment["weight_global_byte_offset"])
                    + int(segment["weight_bytes"]),
                    int(segment["scale_global_byte_offset"])
                    + int(segment["scale_bytes"]),
                )
        relevant_norms = {
            "layer_2_mixer_norm",
            "layer_2_query_norm",
            "layer_2_key_norm",
        }
        payloads: list[tuple[int, bytes]] = []
        for offset, payload in lfm2_static_frontend._rmsnorm_static_parameter_payloads(
            MODEL, model, plan
        ):
            if any(
                offset
                in (
                    int(plan["rmsnorm_static_parameters"]["entries"][name]["gamma_codes_global_byte_offset"]),
                    int(plan["rmsnorm_static_parameters"]["entries"][name]["qnorm_global_byte_offset"]),
                )
                for name in relevant_norms
            ):
                payloads.append((offset, payload))
        attention_offsets = {
            int(attention_entry[f"{name}_global_byte_offset"])
            for name in (
                "query_requant",
                "key_requant",
                "value_requant",
                "score_requant",
                "softmax",
                "context_requant",
                "mixer_residual_requant",
            )
        }
        payloads.extend(
            (offset, payload)
            for offset, payload in (
                lfm2_static_frontend._attention_static_parameter_payloads(plan)
            )
            if offset in attention_offsets
        )
        for offset, payload in payloads:
            required_end = max(required_end, offset + len(payload))
        weight_image = bytearray(required_end + 8)
        for name in linear_names:
            tensor = model.tensor(name)
            raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
                MODEL, model, name
            )
            packed = lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
                raw, int(tensor.dimensions[0]), int(tensor.dimensions[1])
            )
            for segment in plan["linear_plans"][name]["segments"]:
                source = int(segment["weight_byte_offset"])
                count = int(segment["weight_bytes"])
                destination = int(segment["weight_global_byte_offset"])
                weight_image[destination : destination + count] = (
                    packed.weight_bytes[source : source + count]
                )
                source = int(segment["scale_byte_offset"])
                count = int(segment["scale_bytes"])
                destination = int(segment["scale_global_byte_offset"])
                weight_image[destination : destination + count] = (
                    lfm2_static_frontend._fold_binary32_scales(
                        packed.scale_bytes[source : source + count], mixer_scale
                    )
                )
        for offset, payload in payloads:
            weight_image[offset : offset + len(payload)] = payload

        kv_entries = {
            str(item["cache_kind"]): item
            for item in plan["kv_cache_layout"]["entries"]
            if int(item["layer"]) == layer_index
        }
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "attention_front.cmd.bin"
            weight_path = case / "attention_front.weights.bin"
            kv_path = case / "attention_front.kv.bin"
            input_path = case / "attention_front.input.bin"
            expected_query_path = case / "attention_front.query.bin"
            expected_key_path = case / "attention_front.key.bin"
            expected_value_path = case / "attention_front.value.bin"
            runner = case / "attention_front_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            artifact = lfm2_static_frontend.write_kv_initialization_image(
                plan, kv_path
            )
            self.assertEqual(artifact["bytes"], 15_728_640)
            input_path.write_bytes(input_int8.tobytes())
            expected_query_path.write_bytes(expected_query.tobytes())
            expected_key_path.write_bytes(expected_key.tobytes())
            expected_value_path.write_bytes(expected_value.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_attention_front_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(weight_path),
                    str(kv_path),
                    str(input_path),
                    str(expected_query_path),
                    str(expected_key_path),
                    str(expected_value_path),
                    str(position),
                    str(kv_entries["key"]["global_byte_offset"]),
                    str(kv_entries["value"]["global_byte_offset"]),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "LFM2 Attention front: Q=1024 K/V=512 exact, KV appended",
                completed.stdout,
            )

    def test_real_attention_short_context_core_matches_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        layer_index = 2
        valid_tokens = 12
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = (
            lfm2_static_frontend.build_attention_short_context_core_kernel_document(
                plan, layer_index, valid_tokens=valid_tokens
            )
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 230)
        self.assertEqual(
            document["metadata"]["gqa_query_heads_per_kv_head"], 2
        )
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 0)
        self.assertFalse(document["metadata"]["causal_mask_materialization"])
        for candidate in (2, 5, 8, 10, 12, 14):
            candidate_document = (
                lfm2_static_frontend.build_attention_short_context_core_kernel_document(
                    plan, candidate, valid_tokens=valid_tokens
                )
            )
            candidate_operations, _ = (
                lfm2_static_frontend.npu_assembler.compile_document(
                    candidate_document
                )
            )
            self.assertEqual(len(candidate_operations), 230)

        entry = plan["attention_static_parameters"]["entries"][
            str(layer_index)
        ]
        parameter_names = {"score_requant", "softmax", "context_requant"}
        parameter_offsets = {
            int(entry[f"{name}_global_byte_offset"])
            for name in parameter_names
        }
        payloads = [
            (offset, payload)
            for offset, payload in (
                lfm2_static_frontend._attention_static_parameter_payloads(plan)
            )
            if offset in parameter_offsets
        ]
        required_weight_bytes = max(
            offset + len(payload) for offset, payload in payloads
        )
        weight_image = bytearray(required_weight_bytes + 8)
        for offset, payload in payloads:
            weight_image[offset : offset + len(payload)] = payload

        kv_entries = {
            str(item["cache_kind"]): item
            for item in plan["kv_cache_layout"]["entries"]
            if int(item["layer"]) == layer_index
        }
        required_kv_bytes = max(
            int(item["global_byte_offset"]) + valid_tokens * 512
            for item in kv_entries.values()
        )
        kv_image = bytearray(required_kv_bytes + 8)
        key_record = np.asarray(
            [
                ((head * 13 + feature * 7 + 3) % 31) - 15
                for head in range(8)
                for feature in range(64)
            ],
            dtype=np.int8,
        )
        value_record = np.asarray(
            [
                ((head * 11 + feature * 5 + 9) % 31) - 15
                for head in range(8)
                for feature in range(64)
            ],
            dtype=np.int8,
        )
        for token in range(valid_tokens):
            key_offset = (
                int(kv_entries["key"]["global_byte_offset"]) + token * 512
            )
            value_offset = (
                int(kv_entries["value"]["global_byte_offset"]) + token * 512
            )
            kv_image[key_offset : key_offset + 512] = key_record.tobytes()
            kv_image[value_offset : value_offset + 512] = value_record.tobytes()
        query = np.asarray(
            [((index * 17 + 5) % 61) - 30 for index in range(1024)],
            dtype=np.int8,
        )
        expected_probability = int(
            round(
                (1.0 / valid_tokens)
                / float(entry["probability_scale"])
            )
        )
        context_params = (
            lfm2_static_frontend.integer_requant.prepare_qrequant_parameters(
                float(entry["context_accumulator_scale"]),
                float(entry["context_output_scale"]),
                0,
                "int8",
            )
        )
        expected_context = bytearray()
        for query_head in range(16):
            value_head = value_record[
                (query_head // 2) * 64 : (query_head // 2 + 1) * 64
            ]
            for value in value_head:
                quantized = (
                    lfm2_static_frontend.integer_requant.reference_qrequant(
                        expected_probability * valid_tokens * int(value),
                        context_params,
                    )
                )
                expected_context.append(quantized & 0xFF)

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "attention_core.cmd.bin"
            weight_path = case / "attention_core.weights.bin"
            kv_path = case / "attention_core.kv.bin"
            query_path = case / "attention_core.query.bin"
            expected_path = case / "attention_core.expected.bin"
            runner = case / "attention_core_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            kv_path.write_bytes(kv_image)
            query_path.write_bytes(query.tobytes())
            expected_path.write_bytes(expected_context)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_attention_core_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(weight_path),
                    str(kv_path),
                    str(query_path),
                    str(expected_path),
                    str(valid_tokens),
                    str(expected_probability),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "LFM2 Attention core: T=12 GQA QK/Softmax/PV exact",
                completed.stdout,
            )

    def test_real_attention_tiled_context_core_matches_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        layer_index = 2
        valid_tokens = 17
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=4096)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = lfm2_static_frontend.build_attention_context_core_kernel_document(
            plan, layer_index, valid_tokens=valid_tokens
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 408)
        self.assertTrue(document["metadata"]["pv_accumulates_across_tiles"])
        self.assertEqual(document["metadata"]["score_row_stride"], 32)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 0)
        self.assertTrue(
            any(
                operation["opcode"] == "DIRECT_GEMM"
                and operation["fields"]["matrix"]["accumulate_c"]
                for operation in document["operations"]
            )
        )

        maximum = lfm2_static_frontend.build_attention_context_core_kernel_document(
            plan, layer_index, valid_tokens=4096
        )
        maximum_operations, maximum_image = (
            lfm2_static_frontend.npu_assembler.compile_document(maximum)
        )
        self.assertEqual(len(maximum_operations), 46_372)
        self.assertEqual(len(maximum_image), 46_372 * 16)
        maximum_softmax = [
            operation
            for operation in maximum["operations"]
            if operation["opcode"] == "SOFTMAX"
        ]
        self.assertEqual(len(maximum_softmax), 16 * 16 * 3)
        self.assertEqual(
            [
                operation["fields"]["complex"]["slice_role"]
                for operation in maximum_softmax[:48]
            ],
            ["reduce0_partial"] * 15
            + ["reduce0_final"]
            + ["reduce1_partial"] * 15
            + ["reduce1_final"]
            + ["output_partial"] * 15
            + ["output_final"],
        )

        entry = plan["attention_static_parameters"]["entries"][
            str(layer_index)
        ]
        parameter_offsets = {
            int(entry[f"{name}_global_byte_offset"])
            for name in ("score_requant", "softmax", "context_requant")
        }
        payloads = [
            (offset, payload)
            for offset, payload in (
                lfm2_static_frontend._attention_static_parameter_payloads(plan)
            )
            if offset in parameter_offsets
        ]
        weight_image = bytearray(
            max(offset + len(payload) for offset, payload in payloads) + 8
        )
        for offset, payload in payloads:
            weight_image[offset : offset + len(payload)] = payload

        kv_entries = {
            str(item["cache_kind"]): item
            for item in plan["kv_cache_layout"]["entries"]
            if int(item["layer"]) == layer_index
        }
        kv_image = bytearray(
            max(
                int(item["global_byte_offset"]) + valid_tokens * 512
                for item in kv_entries.values()
            )
            + 8
        )
        key_record = np.asarray(
            [
                ((head * 13 + feature * 7 + 3) % 31) - 15
                for head in range(8)
                for feature in range(64)
            ],
            dtype=np.int8,
        )
        value_record = np.asarray(
            [
                ((head * 11 + feature * 5 + 9) % 31) - 15
                for head in range(8)
                for feature in range(64)
            ],
            dtype=np.int8,
        )
        for token in range(valid_tokens):
            for kind, record in (("key", key_record), ("value", value_record)):
                offset = (
                    int(kv_entries[kind]["global_byte_offset"]) + token * 512
                )
                kv_image[offset : offset + 512] = record.tobytes()
        query = np.asarray(
            [((index * 17 + 5) % 61) - 30 for index in range(1024)],
            dtype=np.int8,
        )
        expected_probability = int(
            round(
                (1.0 / valid_tokens)
                / float(entry["probability_scale"])
            )
        )
        context_params = (
            lfm2_static_frontend.integer_requant.prepare_qrequant_parameters(
                float(entry["context_accumulator_scale"]),
                float(entry["context_output_scale"]),
                0,
                "int8",
            )
        )
        expected_context = bytearray()
        for query_head in range(16):
            value_head = value_record[
                (query_head // 2) * 64 : (query_head // 2 + 1) * 64
            ]
            for value in value_head:
                expected_context.append(
                    lfm2_static_frontend.integer_requant.reference_qrequant(
                        expected_probability * valid_tokens * int(value),
                        context_params,
                    )
                    & 0xFF
                )

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "attention_tiled_core.cmd.bin"
            weight_path = case / "attention_tiled_core.weights.bin"
            kv_path = case / "attention_tiled_core.kv.bin"
            query_path = case / "attention_tiled_core.query.bin"
            expected_path = case / "attention_tiled_core.expected.bin"
            runner = case / "attention_tiled_core_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            kv_path.write_bytes(kv_image)
            query_path.write_bytes(query.tobytes())
            expected_path.write_bytes(expected_context)
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_attention_tiled_core_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(weight_path),
                    str(kv_path),
                    str(query_path),
                    str(expected_path),
                    str(valid_tokens),
                    str(expected_probability),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "LFM2 tiled Attention core: T=17 GQA QK/Softmax/PV exact",
                completed.stdout,
            )

    def test_all_attention_layers_form_complete_static_layer_programs(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=4096)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        expected_counts = {2: 4501, 5: 4501, 8: 4501, 10: 4501, 12: 4504, 14: 4505}
        for layer_index, expected_count in expected_counts.items():
            document = lfm2_static_frontend.build_attention_layer_kernel_document(
                plan,
                layer_index,
                valid_tokens=17,
                input_residual_fp32_l1_addr=0x68000,
                input_residual_int8_l1_addr=0x6A000,
                output_residual_fp32_l1_addr=0x69000,
                output_residual_int8_l1_addr=0x6A400,
            )
            operations, command_image = (
                lfm2_static_frontend.npu_assembler.compile_document(document)
            )
            self.assertEqual(len(operations), expected_count)
            self.assertEqual(len(command_image), expected_count * 16)
            self.assertEqual(document["metadata"]["valid_tokens"], 17)
            self.assertEqual(
                document["metadata"]["position_contract"],
                "runtime_position_equals_valid_tokens_minus_one",
            )
            self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 0)
            self.assertEqual(document["metadata"]["intermediate_cpu_copy_bytes"], 0)
            self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])
            self.assertTrue(
                any(
                    operation["opcode"] == "DIRECT_GEMM"
                    and operation["fields"]["matrix"].get("accumulate_c", False)
                    for operation in document["operations"]
                )
            )
            residual_adds = [
                operation
                for operation in document["operations"]
                if operation["opcode"] == "FP32_ADD"
            ]
            self.assertGreaterEqual(len(residual_adds), 8)

        restored = lfm2_static_frontend.build_attention_layer_kernel_document(
            plan,
            2,
            valid_tokens=17,
            input_residual_fp32_l1_addr=0x68000,
            input_residual_int8_l1_addr=0x6A000,
            output_residual_fp32_l1_addr=0x69000,
            output_residual_int8_l1_addr=0x6A400,
            initial_weight_window=0,
            restore_weight_window=True,
        )
        self.assertEqual(restored["metadata"]["final_weight_window"], 0)
        self.assertEqual(restored["operations"][-1]["opcode"], "SET_WEIGHT_WINDOW")
        self.assertEqual(
            restored["operations"][-1]["fields"]["control"]["weight_window"],
            0,
        )
        with self.assertRaisesRegex(lfm2_static_frontend.LFM2FrontendError, "overlap"):
            lfm2_static_frontend.build_attention_mixer_layer_kernel_document(
                plan,
                2,
                valid_tokens=17,
                input_residual_fp32_l1_addr=0x68000,
                input_residual_int8_l1_addr=0x6A000,
                output_residual_fp32_l1_addr=0x68000,
                output_residual_int8_l1_addr=0x6C000,
            )

    def test_real_attention_mixer_chain_runs_in_cmodel(self) -> None:
        """Run front, tiled context, output projection, and residual in one stream."""

        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        layer_index = 2
        valid_tokens = 17
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = lfm2_static_frontend.build_attention_mixer_layer_kernel_document(
            plan,
            layer_index,
            valid_tokens=valid_tokens,
            input_residual_fp32_l1_addr=0x68000,
            input_residual_int8_l1_addr=0x6A000,
            output_residual_fp32_l1_addr=0x6B000,
            output_residual_int8_l1_addr=0x6C000,
        )
        operations, command_image = (
            lfm2_static_frontend.npu_assembler.compile_document(document)
        )
        self.assertEqual(len(operations), 1_248)
        self.assertEqual(len(command_image), len(operations) * 16)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 0)
        self.assertEqual(document["metadata"]["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(document["metadata"]["runtime_cpu_vector_math"])

        model = lfm2_static_frontend.lfm2_gguf.read_gguf(MODEL)
        attention_entry = plan["attention_static_parameters"]["entries"][
            str(layer_index)
        ]
        linear_names = (
            "blk.2.attn_q.weight",
            "blk.2.attn_k.weight",
            "blk.2.attn_v.weight",
            "blk.2.attn_output.weight",
        )
        required_end = 0
        for name in linear_names:
            for segment in plan["linear_plans"][name]["segments"]:
                required_end = max(
                    required_end,
                    int(segment["weight_global_byte_offset"])
                    + int(segment["weight_bytes"]),
                    int(segment["scale_global_byte_offset"])
                    + int(segment["scale_bytes"]),
                )
        relevant_norms = {
            "layer_2_mixer_norm",
            "layer_2_query_norm",
            "layer_2_key_norm",
        }
        payloads: list[tuple[int, bytes]] = []
        norm_entries = plan["rmsnorm_static_parameters"]["entries"]
        required_norm_offsets = {
            int(norm_entries[name][field])
            for name in relevant_norms
            for field in ("gamma_codes_global_byte_offset", "qnorm_global_byte_offset")
        }
        payloads.extend(
            (offset, payload)
            for offset, payload in lfm2_static_frontend._rmsnorm_static_parameter_payloads(
                MODEL, model, plan
            )
            if offset in required_norm_offsets
        )
        attention_offsets = {
            int(attention_entry[f"{name}_global_byte_offset"])
            for name in (
                "query_requant",
                "key_requant",
                "value_requant",
                "score_requant",
                "softmax",
                "context_requant",
                "mixer_residual_requant",
            )
        }
        payloads.extend(
            (offset, payload)
            for offset, payload in lfm2_static_frontend._attention_static_parameter_payloads(
                plan
            )
            if offset in attention_offsets
        )
        for offset, payload in payloads:
            required_end = max(required_end, offset + len(payload))
        weight_image = bytearray(required_end + 8)
        for name in linear_names:
            tensor = model.tensor(name)
            raw = lfm2_static_frontend.lfm2_gguf.read_tensor_bytes(
                MODEL, model, name
            )
            packed = lfm2_static_frontend.lfm2_gguf.pack_q4_0_direct_w4a8(
                raw, int(tensor.dimensions[0]), int(tensor.dimensions[1])
            )
            activation_scale = float(plan["linear_plans"][name]["activation_scale"])
            for segment in plan["linear_plans"][name]["segments"]:
                source = int(segment["weight_byte_offset"])
                count = int(segment["weight_bytes"])
                destination = int(segment["weight_global_byte_offset"])
                weight_image[destination : destination + count] = (
                    packed.weight_bytes[source : source + count]
                )
                source = int(segment["scale_byte_offset"])
                count = int(segment["scale_bytes"])
                destination = int(segment["scale_global_byte_offset"])
                weight_image[destination : destination + count] = (
                    lfm2_static_frontend._fold_binary32_scales(
                        packed.scale_bytes[source : source + count], activation_scale
                    )
                )
        for offset, payload in payloads:
            weight_image[offset : offset + len(payload)] = payload

        input_int8 = np.asarray(
            [((index * 37 + 11) % 255) - 127 for index in range(1024)],
            dtype=np.int8,
        )
        input_fp32 = np.asarray(
            [((index * 19) % 97 - 48) / 32.0 for index in range(1024)],
            dtype="<f4",
        )
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "attention_mixer.cmd.bin"
            weight_path = case / "attention_mixer.weights.bin"
            kv_path = case / "attention_mixer.kv.bin"
            input_fp32_path = case / "attention_mixer.input_fp32.bin"
            input_int8_path = case / "attention_mixer.input_int8.bin"
            runner = case / "attention_mixer_runner"
            command_path.write_bytes(command_image)
            weight_path.write_bytes(weight_image)
            lfm2_static_frontend.write_kv_initialization_image(plan, kv_path)
            input_fp32_path.write_bytes(input_fp32.tobytes())
            input_int8_path.write_bytes(input_int8.tobytes())
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests" / "lfm2_attention_mixer_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(command_path),
                    str(weight_path),
                    str(kv_path),
                    str(input_fp32_path),
                    str(input_int8_path),
                    str(valid_tokens - 1),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn(
            "LFM2 Attention mixer: commands=1248", completed.stdout
        )
        self.assertIn("residuals-updated", completed.stdout)

    def test_static_decode_token_composes_layers_tail_and_scalar_contract(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        manifest = lfm2_static_frontend.build_static_decode_dispatch_manifest(
            plan, position=16
        )

        self.assertEqual(manifest["format"], "lfm2_static_decode_dispatch_v1")
        self.assertEqual(manifest["decode"]["position"], 16)
        self.assertEqual(manifest["decode"]["valid_tokens"], 17)
        self.assertEqual(manifest["decode"]["variant_strategy"], "single_fixed_position")
        self.assertEqual(manifest["decode"]["full_context_variant_count"], 32)
        self.assertFalse(
            manifest["decode"]["persistent_long_context_deployment_ready"]
        )
        self.assertEqual(len(manifest["dispatch_programs"]), 19)
        self.assertEqual(manifest["metadata"]["command_count"], 107_962)
        self.assertEqual(
            manifest["metadata"]["lm_head_pipeline_segment_count"], 4_096
        )
        self.assertEqual(
            manifest["metadata"]["lm_head_pipeline_dependency_event_count"], 254
        )
        self.assertEqual(
            manifest["metadata"]["lm_head_pipeline_event_group_segments"], 64
        )
        self.assertTrue(manifest["metadata"]["lm_head_pipeline_scale_preload"])
        self.assertEqual(
            manifest["metadata"]["lm_head_pipeline_event_rearm_command_count"],
            16_252,
        )
        self.assertTrue(manifest["metadata"]["whole_token_executable"])
        self.assertEqual(manifest["metadata"]["runtime_cpu_bytes_per_token"], 8)
        self.assertEqual(
            manifest["metadata"]["runtime_cpu_scalar_payload_bytes_per_token"],
            8,
        )
        self.assertEqual(
            manifest["metadata"]["runtime_cpu_large_tensor_bytes_per_token"], 0
        )
        self.assertEqual(manifest["metadata"]["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(manifest["metadata"]["runtime_cpu_vector_math"])
        self.assertFalse(manifest["metadata"]["runtime_cpu_floating_point_math"])
        scalar = manifest["metadata"]["host_l1_scalar_interface"]
        self.assertEqual(scalar["input_token_l1_addr"], lfm2_static_frontend.EMBED_INDEX_L1)
        self.assertEqual(scalar["next_token_l1_addr"], 0x9E000)
        self.assertEqual(scalar["input_token_bytes"], 4)
        self.assertEqual(scalar["next_token_bytes"], 4)

        layer_stages = [stage for stage in manifest["stages"] if "layer" in stage]
        self.assertEqual([stage["layer"] for stage in layer_stages], list(range(16)))
        self.assertEqual(
            [stage["input_residual"]["name"] for stage in layer_stages],
            [
                "embedding",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
                "residual_b",
                "residual_a",
            ],
        )
        self.assertEqual(
            [stage["output_residual"]["name"] for stage in layer_stages],
            ["residual_a", "residual_b"] * 8,
        )
        self.assertEqual(
            manifest["metadata"]["final_backbone_residual"]["int8_l1_addr"],
            lfm2_static_frontend.LAYER_RESIDUAL_INT8_B_L1,
        )
        shortconv = manifest["persistent_state"]["shortconv"]
        self.assertEqual(len(shortconv), 10)
        self.assertEqual(
            [item["l1_addr"] for item in shortconv],
            [
                lfm2_static_frontend.SHORTCONV_STATE_L1_BASE
                + index * lfm2_static_frontend.SHORTCONV_STATE_BYTES
                for index in range(10)
            ],
        )
        self.assertEqual(shortconv[-1]["l1_addr"] + shortconv[-1]["bytes"], 0x9E000)
        state_init = manifest["metadata"]["state_initialization"]
        self.assertEqual(
            state_init["artifact_kind"],
            "lfm2_static_decode_state_init_cmd128",
        )
        self.assertEqual(state_init["executor"], "npu_dma_fill")
        self.assertEqual(state_init["launch_phase"], "before_first_run_token")
        self.assertEqual(
            state_init["execution_frequency"],
            "once_per_decode_session_before_first_run_token",
        )
        self.assertTrue(state_init["must_not_run_between_tokens"])
        self.assertTrue(
            state_init["shortconv_state_persists_across_run_token_calls"]
        )
        self.assertFalse(state_init["runtime_cpu_memset"])
        self.assertFalse(state_init["runtime_host_l1_bulk_window"])
        self.assertEqual(state_init["cleared_bytes"], 122_880)
        self.assertEqual(state_init["range_count"], 10)
        self.assertEqual(
            manifest["persistent_state"]["shortconv_initialization"], state_init
        )
        self.assertTrue(manifest["metadata"]["shortconv_l1_state_init_required"])
        self.assertTrue(
            manifest["persistent_state"]["shortconv_l1_state_init_required"]
        )
        state_init_reference = manifest["metadata"]["shortconv_l1_state_init_artifact"]
        self.assertEqual(
            state_init_reference["artifact_kind"],
            "lfm2_static_decode_state_init_cmd128",
        )
        self.assertEqual(
            state_init_reference["format"],
            "lfm2_static_decode_state_init_cmd128_v1",
        )
        self.assertTrue(state_init_reference["required"])
        self.assertFalse(state_init_reference["emitted"])
        self.assertIsNone(state_init_reference["file"])
        attention = manifest["persistent_state"]["attention"]
        self.assertEqual([item["valid_tokens"] for item in attention], [17] * 6)

        chain = manifest["weight_window_chain"]
        self.assertEqual(len(chain), 17)
        self.assertEqual(chain[0], {"stage": "layer_0", "layer": 0, "initial": 0, "final": 0})
        self.assertEqual(chain[-1]["stage"], "final_token_tail")
        self.assertEqual(chain[-1]["initial"], 10)
        self.assertEqual(chain[-1]["final"], 15)
        self.assertTrue(
            all(
                left["final"] == right["initial"]
                for left, right in zip(chain, chain[1:])
            )
        )
        self.assertEqual(
            manifest["weight_window_contract"]["natural_final_window"], 15
        )
        self.assertEqual(
            manifest["weight_window_contract"]["effective_final_window"], 15
        )
        tail = manifest["stages"][-1]
        self.assertEqual(tail["stage"], "final_token_tail")
        self.assertEqual(tail["input_residual"]["int8_l1_addr"], 0x6A400)
        self.assertEqual(tail["logits_l1_addr"], 0xC0000)
        self.assertEqual(tail["next_token_l1_addr"], 0x9E000)
        self.assertEqual(
            tail["l1_layout"]["scratch_range"], {"start": 0x60000, "end": 0x68000}
        )
        self.assertEqual(
            tail["l1_layout"]["pipeline_range"],
            {"start": 0x70000, "end": 0x7C000},
        )
        self.assertEqual(tail["lm_head_pipeline_segment_count"], 4_096)
        self.assertEqual(tail["lm_head_pipeline_dependency_event_count"], 254)
        self.assertEqual(tail["lm_head_pipeline_event_group_segments"], 64)
        self.assertTrue(tail["lm_head_pipeline_scale_preload"])
        self.assertEqual(tail["lm_head_pipeline_event_rearm_command_count"], 16_252)
        self.assertEqual(tail["static_weight_patch_application"], "common_weight_exporter")
        self.assertEqual(len(tail["static_weight_patches"]), 1)

        document = lfm2_static_frontend.build_static_decode_token_kernel_document(
            plan, position=16
        )
        operations, image = lfm2_static_frontend.npu_assembler.compile_document(
            document
        )
        self.assertEqual(len(operations), 107_962)
        self.assertEqual(len(image), 107_962 * 16)
        pipeline_event_ids = [
            int(operation["signal_event"])
            for operation in document["operations"]
            if "signal_event" in operation
        ]
        self.assertEqual(max(pipeline_event_ids), 253)
        self.assertTrue(all(event_id <= 254 for event_id in pipeline_event_ids))
        self.assertEqual(
            sum(
                operation["opcode"] == "EVENT_REARM"
                for operation in document["operations"]
            ),
            16_252,
        )
        self.assertTrue(document["metadata"]["fixed_position_token_executable"])
        self.assertEqual(document["metadata"]["next_token_l1_addr"], 0x9E000)
        self.assertEqual(document["metadata"]["runtime_cpu_bytes_per_token"], 8)
        self.assertEqual(
            document["metadata"]["runtime_cpu_scalar_result_bytes_per_token"], 4
        )
        self.assertEqual(
            document["metadata"]["static_weight_patches"],
            manifest["metadata"]["tail_static_weight_patches"],
        )

    def test_static_decode_can_restore_only_the_final_weight_window(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        manifest = lfm2_static_frontend.build_static_decode_dispatch_manifest(
            plan, position=16, restore_final_weight_window=True
        )
        self.assertEqual(manifest["metadata"]["command_count"], 112_021)
        self.assertEqual(
            manifest["weight_window_contract"]["natural_final_window"], 15
        )
        self.assertEqual(
            manifest["weight_window_contract"]["effective_final_window"], 0
        )
        self.assertFalse(manifest["weight_window_contract"]["inter_layer_restore"])
        self.assertEqual(manifest["stages"][-1]["stage"], "final_weight_window_restore")
        self.assertEqual(manifest["stages"][-1]["initial_weight_window"], 15)
        self.assertEqual(manifest["stages"][-1]["final_weight_window"], 0)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "decode_t17.manifest.json"
            artifact = lfm2_static_frontend.write_static_decode_dispatch_manifest(
                plan, output, position=16
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertFalse(artifact["contains_documents"])
        self.assertGreater(artifact["bytes"], 10_000)
        self.assertEqual(saved["metadata"]["next_token_l1_addr"], 0x9E000)
        self.assertTrue(
            plan["capability_gates"]["static_decode_dispatch_manifest_emitted"]
        )

    def test_static_decode_can_explicitly_emit_an_ordered_lm_head_tail(self) -> None:
        """The serial replay mode keeps the deployed pipeline default intact."""

        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        document = lfm2_static_frontend.build_static_decode_token_kernel_document(
            plan, position=16, lm_head_pipeline_segment_count=0
        )
        operations, image = lfm2_static_frontend.npu_assembler.compile_document(
            document
        )

        self.assertEqual(len(operations), 91_710)
        self.assertEqual(len(image), 91_710 * 16)
        self.assertFalse(document["metadata"]["lm_head_pipeline_enabled"])
        self.assertEqual(document["metadata"]["lm_head_pipeline_segment_count"], 0)
        self.assertEqual(
            document["metadata"]["lm_head_pipeline_dependency_event_count"], 0
        )
        self.assertIsNone(
            document["metadata"]["lm_head_pipeline_event_group_segments"]
        )
        self.assertEqual(
            document["metadata"]["lm_head_pipeline_event_rearm_command_count"], 0
        )
        self.assertIsNone(document["metadata"]["tail_l1_layout"]["pipeline_range"])
        self.assertFalse(
            any(
                operation["opcode"] == "EVENT_REARM"
                for operation in document["operations"]
            )
        )
        self.assertTrue(
            all(
                operation["flags"].get("ordered", False)
                for operation in document["operations"]
            )
        )
        self.assertTrue(
            all(not operation.get("depends_on") for operation in document["operations"])
        )

    def test_static_decode_backbone_gate_pipeline_is_explicit_and_scoped(self) -> None:
        """A selected Q4 gate overlaps only inside its documented stage arena."""

        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        manifest = lfm2_static_frontend.build_static_decode_dispatch_manifest(
            plan,
            position=16,
            include_documents=True,
            backbone_ffn_pipeline_layers=(0,),
        )
        self.assertEqual(
            manifest["metadata"]["backbone_ffn_pipeline_layers"], [0]
        )
        self.assertEqual(
            manifest["metadata"]["backbone_ffn_pipeline_l1_layout"],
            {
                "weight_l1_addrs": [0x70000, 0x76000],
                "partial_l1_addrs": [0x74000, 0x7A000],
                "scale_l1_addrs": [0x75000, 0x7B000],
                "event_group_segments": 50,
                "lifetime": "one_backbone_layer_between_ordered_boundaries",
            },
        )
        layer0 = next(
            stage for stage in manifest["stages"] if stage.get("layer") == 0
        )
        layer1 = next(
            stage for stage in manifest["stages"] if stage.get("layer") == 1
        )
        self.assertTrue(layer0["dependency_scheduled"])
        self.assertEqual(layer0["ffn_linear_pipeline_roles"], ["gate"])
        self.assertFalse(layer1["dependency_scheduled"])
        gate = layer0["ffn_linear_pipelines"]["gate"]
        self.assertEqual(gate["segment_count"], 288)
        self.assertEqual(gate["bank_count"], 2)
        self.assertEqual(gate["dependency_event_count"], 198)
        self.assertEqual(gate["event_group_segments"], 50)
        self.assertEqual(gate["event_rearm_command_count"], 1140)
        self.assertEqual(
            gate["workspace"]["weight_l1_addrs"], [0x70000, 0x76000]
        )

        layer0_document = layer0["document"]
        non_ordered = [
            operation
            for operation in layer0_document["operations"]
            if not operation.get("flags", {}).get("ordered", False)
        ]
        self.assertEqual(len(non_ordered), 1152)
        self.assertTrue(
            all(
                operation["name"].startswith("blk.0.ffn_gate.weight.linear.")
                for operation in non_ordered
            )
        )
        self.assertEqual(
            sum(
                operation["opcode"] == "EVENT_REARM"
                for operation in layer0_document["operations"]
            ),
            1140,
        )
        signal_ids = [
            int(operation["signal_event"])
            for operation in layer0_document["operations"]
            if "signal_event" in operation
        ]
        self.assertEqual(max(signal_ids), 197)

        document = lfm2_static_frontend.build_static_decode_token_kernel_document(
            plan, position=16, backbone_ffn_pipeline_layers=(0,)
        )
        operations, image = lfm2_static_frontend.npu_assembler.compile_document(
            document
        )
        self.assertEqual(len(operations), 113_160)
        self.assertEqual(len(image), 113_160 * 16)

    def test_static_decode_token_image_reports_scalar_handoff_and_tail_layout(self) -> None:
        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "decode_t17.cmd128.bin"
            artifact = lfm2_static_frontend.write_static_decode_token_image(
                plan, output, position=16
            )
            image = output.read_bytes()

        self.assertEqual(artifact["format"], "lfm2_static_decode_token_cmd128_v1")
        self.assertEqual(artifact["artifact_kind"], "lfm2_static_decode_token_cmd128")
        self.assertEqual(artifact["position"], 16)
        self.assertEqual(artifact["valid_tokens"], 17)
        self.assertEqual(artifact["commands"], 107_962)
        self.assertEqual(artifact["command_count"], 107_962)
        self.assertEqual(artifact["bytes"], 107_962 * 16)
        self.assertEqual(artifact["command_bytes"], 107_962 * 16)
        self.assertEqual(artifact["lm_head_pipeline_segment_count"], 4_096)
        self.assertEqual(artifact["lm_head_pipeline_dependency_event_count"], 254)
        self.assertEqual(artifact["lm_head_pipeline_event_group_segments"], 64)
        self.assertTrue(artifact["lm_head_pipeline_scale_preload"])
        self.assertEqual(
            artifact["lm_head_pipeline_event_rearm_command_count"], 16_252
        )
        self.assertEqual(artifact["sha256"], hashlib.sha256(image).hexdigest())
        self.assertEqual(
            artifact["input_token_l1_address"],
            lfm2_static_frontend.EMBED_INDEX_L1,
        )
        self.assertEqual(artifact["next_token_l1_addr"], 0x9E000)
        self.assertEqual(artifact["output_token_l1_address"], 0x9E000)
        self.assertEqual(artifact["runtime_cpu_bytes_per_token"], 8)
        self.assertEqual(artifact["runtime_cpu_scalar_token_bytes_per_token"], 4)
        self.assertEqual(artifact["runtime_cpu_scalar_result_bytes_per_token"], 4)
        self.assertEqual(artifact["runtime_cpu_large_tensor_bytes_per_token"], 0)
        self.assertEqual(artifact["intermediate_cpu_copy_bytes"], 0)
        self.assertFalse(artifact["runtime_cpu_vector_math"])
        self.assertFalse(artifact["runtime_cpu_floating_point_math"])
        self.assertFalse(artifact["runtime_cpu_float_math"])
        self.assertFalse(artifact["static_weight_patches_applied"])
        self.assertEqual(artifact["static_weight_patch_application"], "common_weight_exporter")
        self.assertEqual(len(artifact["static_weight_patches"]), 1)
        self.assertTrue(artifact["shortconv_l1_state_init_required"])
        self.assertTrue(artifact["state_initializer_is_outside_token_program"])
        self.assertFalse(artifact["shortconv_l1_state_init_artifact"]["emitted"])
        self.assertIsNone(artifact["shortconv_l1_state_init_artifact"]["file"])
        self.assertEqual(
            artifact["host_l1_scalar_interface"],
            {
                "input_token_l1_addr": lfm2_static_frontend.EMBED_INDEX_L1,
                "input_token_bytes": 4,
                "next_token_l1_addr": 0x9E000,
                "next_token_bytes": 4,
                "aperture_contract": "host_l1_window_after_sequencer_completion",
            },
        )
        tail_layout = artifact["tail_l1_layout"]
        self.assertEqual(tail_layout["scratch_range"], {"start": 0x60000, "end": 0x68000})
        self.assertEqual(
            tail_layout["final_residual_l1_addr"],
            lfm2_static_frontend.LAYER_RESIDUAL_INT8_B_L1,
        )
        self.assertEqual(tail_layout["logits_l1_addr"], 0xC0000)
        self.assertEqual(tail_layout["next_token_l1_addr"], 0x9E000)
        self.assertTrue(artifact["fixed_position"])
        self.assertFalse(artifact["persistent_long_context_deployment_ready"])
        self.assertTrue(
            plan["capability_gates"]["static_decode_backbone_program_emitted"]
        )
        self.assertTrue(
            plan["capability_gates"]["static_decode_token_image_emitted"]
        )

    def test_static_decode_state_init_uses_npu_fill_and_preserves_other_l1(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        plan = lfm2_static_frontend.build_export_plan(MODEL, context_length=32)
        lfm2_static_frontend.load_static_calibration_profile(plan, CALIBRATION)
        manifest = lfm2_static_frontend.build_static_decode_dispatch_manifest(
            plan, position=16
        )
        document = (
            lfm2_static_frontend.build_static_decode_state_init_kernel_document(
                plan, dispatch_manifest=manifest
            )
        )
        operations, image = lfm2_static_frontend.npu_assembler.compile_document(
            document
        )
        metadata = document["metadata"]

        self.assertEqual(len(operations), 10)
        self.assertEqual(len(image), 10 * 16)
        self.assertEqual(metadata["command_count"], 10)
        self.assertEqual(metadata["dma_fill_commands"], 10)
        self.assertEqual(metadata["cleared_bytes"], 122_880)
        self.assertTrue(metadata["state_initializer_is_outside_token_program"])
        self.assertTrue(metadata["shortconv_l1_state_init_required"])
        self.assertFalse(metadata["runtime_cpu_memset"])
        self.assertFalse(metadata["runtime_host_l1_bulk_window"])
        self.assertTrue(
            metadata["shortconv_state_persists_across_run_token_calls"]
        )
        source_operations = document["operations"]
        self.assertTrue(
            all(operation["engine"] == "dma" for operation in source_operations)
        )
        self.assertTrue(
            all(operation["opcode"] == "FILL" for operation in source_operations)
        )
        self.assertTrue(
            all(operation["flags"]["ordered"] for operation in source_operations)
        )
        self.assertEqual(
            [
                operation["fields"]["dma"]["count"]
                for operation in source_operations
            ],
            [lfm2_static_frontend.SHORTCONV_STATE_BYTES] * 10,
        )
        self.assertEqual(
            [entry["l1_addr"] for entry in metadata["ranges"]],
            [
                lfm2_static_frontend.SHORTCONV_STATE_L1_BASE
                + index * lfm2_static_frontend.SHORTCONV_STATE_BYTES
                for index in range(10)
            ],
        )

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), str(library.relative_to(cmodel))],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            command_path = case / "lfm2.state_init.cmd128.bin"
            runner = case / "lfm2_state_init_runner"
            artifact = lfm2_static_frontend.write_static_decode_state_init_image(
                plan,
                command_path,
                dispatch_manifest=manifest,
            )
            self.assertEqual(command_path.read_bytes(), image)
            self.assertEqual(
                artifact["sha256"], hashlib.sha256(command_path.read_bytes()).hexdigest()
            )
            self.assertEqual(artifact["commands"], 10)
            self.assertEqual(artifact["bytes"], 160)
            self.assertEqual(artifact["cleared_bytes"], 122_880)
            self.assertEqual(
                artifact["execution_frequency"],
                "once_per_decode_session_before_first_run_token",
            )
            self.assertTrue(artifact["must_not_run_between_tokens"])
            self.assertTrue(
                artifact["shortconv_state_persists_across_run_token_calls"]
            )
            self.assertFalse(artifact["runtime_cpu_memset"])
            self.assertFalse(artifact["runtime_host_l1_bulk_window"])
            self.assertTrue(
                plan["capability_gates"]["static_decode_state_init_image_emitted"]
            )
            state_init_reference = (
                lfm2_static_frontend._static_decode_state_init_artifact_reference(
                    plan
                )
            )
            self.assertTrue(state_init_reference["required"])
            self.assertTrue(state_init_reference["emitted"])
            self.assertEqual(state_init_reference["file"], command_path.name)
            self.assertEqual(state_init_reference["command_count"], 10)
            self.assertEqual(state_init_reference["bytes"], 160)
            self.assertEqual(state_init_reference["command_bytes"], 160)
            self.assertEqual(state_init_reference["sha256"], artifact["sha256"])
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(
                        ROOT
                        / "tests"
                        / "lfm2_static_decode_state_init_cmodel_runner.c"
                    ),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner), str(command_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn(
            "LFM2 static decode state init: commands=10 cleared=122880",
            completed.stdout,
        )
        self.assertIn("preserved=925696", completed.stdout)


if __name__ == "__main__":
    unittest.main()
