from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.examples.qwen3_int8.run import (
    CModelInt8Linear,
    CModelRuntime,
    NumpyInt8Linear,
    Qwen3Config,
    Qwen3Runner,
    QwenInt8Error,
    RelaxMatmulTemplates,
    apply_rope,
    chat_template_token_ids,
    compare_logits,
    direct_int4_l1_working_set_bytes,
    direct_int8_l1_working_set_bytes,
    main,
    pack_matrix_b,
    pack_int4_rows,
    qwen_linear_bits,
    select_direct_int4_column_block,
    select_direct_int8_column_block,
    symmetric_int4,
    symmetric_int4_per_output,
    symmetric_int4_per_row,
    symmetric_int8,
    symmetric_int8_per_row,
    symmetric_int8_per_output,
)

try:
    import tvm  # noqa: F401

    TVM_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as error:
    TVM_IMPORT_ERROR = error


class Qwen3Int8HelperTests(unittest.TestCase):
    def test_profile_and_quantization(self) -> None:
        document = {
            "model_type": "qwen3",
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
            config = Qwen3Config.load(path)
        self.assertEqual(config.hidden_size, 1024)
        self.assertEqual(config.num_hidden_layers, 28)
        self.assertTrue(config.has_qk_norm)
        with self.assertRaisesRegex(QwenInt8Error, "24-bit"):
            Qwen3Runner(None, config, None, vocab_chunk=16385)

        quantized, scale = symmetric_int8(
            np.asarray([-2.0, 0.0, 1.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            quantized, np.asarray([-127, 0, 64], dtype=np.int8)
        )
        self.assertAlmostEqual(scale, 2.0 / 127.0)

        quantized4, scale4 = symmetric_int4(
            np.asarray([-2.0, 0.0, 1.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            quantized4, np.asarray([-7, 0, 3], dtype=np.int8)
        )
        self.assertAlmostEqual(scale4, 2.0 / 7.0)

        rows, row_scales = symmetric_int8_per_row(
            np.asarray([[1.0, -1.0], [100.0, -50.0]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            rows,
            np.asarray([[127, -127], [127, -64]], dtype=np.int8),
        )
        np.testing.assert_allclose(
            row_scales,
            np.asarray([1.0 / 127.0, 100.0 / 127.0], dtype=np.float32),
        )
        weight, scales = symmetric_int8_per_output(
            np.asarray([[-2.0, 1.0], [-1.0, 4.0]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            weight,
            np.asarray([[-127, 64], [-32, 127]], dtype=np.int8),
        )
        np.testing.assert_allclose(
            scales,
            np.asarray([2.0 / 127.0, 4.0 / 127.0], dtype=np.float32),
        )

    def test_matrix_b_packer_matches_compiler_layout(self) -> None:
        from compiler.traditional import npu_model_compiler

        values = (
            (np.arange(17 * 9, dtype=np.int32) % 255) - 127
        ).astype(np.int8).reshape(17, 9)
        expected = npu_model_compiler.pack_matrix_b_values(
            tuple(int(item) for item in values.reshape(-1)),
            17,
            9,
            "int8",
            npu_model_compiler.TargetConfig(),
        )
        self.assertEqual(pack_matrix_b(values), expected)

        values4 = ((np.arange(17 * 9) % 15) - 7).astype(np.int8).reshape(17, 9)
        expected4 = npu_model_compiler.pack_matrix_b_values(
            tuple(int(item) for item in values4.reshape(-1)),
            17,
            9,
            "int4",
            npu_model_compiler.TargetConfig(),
        )
        self.assertEqual(pack_matrix_b(values4, dtype="int4"), expected4)

    def test_int4_rows_pack_low_nibble_first_and_pad_tail(self) -> None:
        values = np.asarray([[-7, -1, 0, 7, 3], [1, 2, 3, 4, -2]], dtype=np.int8)
        packed = pack_int4_rows(values)
        np.testing.assert_array_equal(
            packed,
            np.asarray([[0xF9, 0x70, 0x03], [0x21, 0x43, 0x0E]], dtype=np.uint8),
        )

    def test_qwen_direct_column_block_uses_full_l1_capacity(self) -> None:
        shapes = [
            (1024, 2048),
            (1024, 1024),
            (2048, 1024),
            (1024, 3072),
            (3072, 1024),
            (1024, 4096),
            (1024, 384),
        ]
        self.assertEqual(select_direct_int8_column_block(shapes, 32), 288)
        self.assertEqual(select_direct_int8_column_block(shapes, 64), 240)
        self.assertEqual(select_direct_int8_column_block(shapes, 1), 320)
        self.assertLessEqual(
            direct_int8_l1_working_set_bytes(32, 3072, 288), 1 << 20
        )
        self.assertGreater(
            direct_int8_l1_working_set_bytes(32, 3072, 304), 1 << 20
        )
        self.assertLessEqual(
            direct_int8_l1_working_set_bytes(64, 3072, 240), 1 << 20
        )
        self.assertGreater(
            direct_int8_l1_working_set_bytes(64, 3072, 256), 1 << 20
        )
        int4_block = select_direct_int4_column_block(shapes, 64)
        self.assertGreaterEqual(int4_block, 192)
        self.assertLessEqual(
            direct_int4_l1_working_set_bytes(64, 3072, int4_block), 1 << 20
        )

    def test_deployment_defaults_separate_prefill_and_decode_shapes(self) -> None:
        from compiler.examples.qwen3_int8.export_deployment import parse_args

        args = parse_args(["--output", "qwen3.npu"])
        self.assertEqual(args.prefill_rows, 64)
        self.assertEqual(args.prefill_columns, 0)
        self.assertEqual(args.decode_columns, 0)
        self.assertEqual(args.linear_bits, 4)
        self.assertEqual(args.quant_group_size, 32)
        self.assertEqual(args.rope_positions, 4096)

    def test_int4_policy_keeps_swiglu_at_int8(self) -> None:
        self.assertEqual(
            qwen_linear_bits(4, "model.layers.0.self_attn.q_proj.weight"), 4
        )
        self.assertEqual(qwen_linear_bits(4, "lm_head"), 4)
        self.assertEqual(
            qwen_linear_bits(4, "model.layers.0.mlp.gate_proj.weight"), 8
        )
        self.assertEqual(qwen_linear_bits(4, ""), 4)
        self.assertEqual(qwen_linear_bits(8, "model.layers.0.mlp.up_proj.weight"), 8)
        self.assertEqual(
            qwen_linear_bits(
                4,
                "model.layers.0.mlp.gate_proj.weight",
                model_type="qwen2",
            ),
            4,
        )

    def test_qwen25_profile_derives_head_dim_and_has_no_qk_norm(self) -> None:
        document = {
            "model_type": "qwen2",
            "hidden_size": 896,
            "intermediate_size": 4864,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "vocab_size": 151936,
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
            config = Qwen3Config.load(path)
        self.assertEqual(config.model_type, "qwen2")
        self.assertEqual(config.head_dim, 64)
        self.assertFalse(config.has_qk_norm)

    def test_awq_config_requires_an_explicit_config_only_opt_in(self) -> None:
        document = {
            "model_type": "qwen2",
            "hidden_size": 896,
            "intermediate_size": 4864,
            "num_hidden_layers": 24,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "vocab_size": 151936,
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": True,
            "quantization_config": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "config.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
            with self.assertRaisesRegex(QwenInt8Error, "dense weights"):
                Qwen3Config.load(path)
            config = Qwen3Config.load(path, allow_quantized=True)
        self.assertEqual(config.model_type, "qwen2")
        self.assertFalse(config.has_qk_norm)

    def test_rope_position_zero_is_identity(self) -> None:
        values = np.arange(2 * 1 * 8, dtype=np.float32).reshape(2, 1, 8)
        rotated = apply_rope(
            values,
            np.asarray([0], dtype=np.int32),
            1000000.0,
        )
        np.testing.assert_array_equal(rotated, values)

    def test_logit_comparison_reports_top_tokens(self) -> None:
        metrics = compare_logits(
            np.asarray([0.0, 3.0, 1.0], dtype=np.float32),
            np.asarray([0.0, 2.0, 1.5], dtype=np.float32),
        )
        self.assertEqual(metrics["reference_token"], 1)
        self.assertEqual(metrics["int8_token"], 1)
        self.assertTrue(metrics["top1_match"])

    def test_top1_requirement_needs_float_reference(self) -> None:
        with self.assertRaisesRegex(QwenInt8Error, "--compare-float"):
            main(["--require-top1-match"])

    def test_chat_template_mapping_is_normalized(self) -> None:
        class Tokenizer:
            @staticmethod
            def apply_chat_template(*_args: object, **_kwargs: object):
                return {"input_ids": [[151644, 872, 151645]]}

        self.assertEqual(
            chat_template_token_ids(
                Tokenizer(),
                [{"role": "user", "content": "你好"}],
                enable_thinking=False,
            ),
            [151644, 872, 151645],
        )


@unittest.skipIf(
    TVM_IMPORT_ERROR is not None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class Qwen3Int8CModelTests(unittest.TestCase):
    def test_direct_int4_uses_packed_rows_and_nibbles(self) -> None:
        rows, inner, columns = 16, 19, 32
        source = ((np.arange(rows * inner) % 15) - 7).astype(np.int8).reshape(rows, inner)
        weight = ((np.arange(inner * columns) * 3 % 15) - 7).astype(np.int8).reshape(inner, columns)
        template = RelaxMatmulTemplates(dtype="int4").get(rows, inner, columns)
        constants = template.constant_image(pack_matrix_b(weight, dtype="int4"))
        with CModelRuntime() as runtime:
            actual = runtime.invoke(template, constants, pack_int4_rows(source))
        np.testing.assert_array_equal(
            actual, source.astype(np.int32) @ weight.astype(np.int32)
        )
        self.assertEqual(template.result.runtime["inputs"][0]["dtype"], "int4")

    def test_direct_int4_prefill_uses_an_encodable_wide_output_tile(self) -> None:
        rows, inner, columns = 16, 32, 496
        source = ((np.arange(rows * inner) % 15) - 7).astype(np.int8).reshape(rows, inner)
        weight = ((np.arange(inner * columns) % 15) - 7).astype(np.int8).reshape(inner, columns)
        template = RelaxMatmulTemplates(dtype="int4").get(rows, inner, columns)
        constants = template.constant_image(pack_matrix_b(weight, dtype="int4"))
        with CModelRuntime() as runtime:
            actual = runtime.invoke(template, constants, pack_int4_rows(source))
        np.testing.assert_array_equal(
            actual, source.astype(np.int32) @ weight.astype(np.int32)
        )

    def test_direct_prefill_handles_k_tail_and_real_qwen_inner(self) -> None:
        templates = RelaxMatmulTemplates()
        with CModelRuntime() as runtime:
            for rows, inner, columns in ((16, 19, 32), (32, 1024, 64)):
                with self.subTest(shape=(rows, inner, columns)):
                    source = (np.arange(rows * inner) % 17 - 8).astype(
                        np.int8).reshape(rows, inner)
                    weight = (np.arange(inner * columns) % 23 - 11).astype(
                        np.int8).reshape(inner, columns)
                    template = templates.get(rows, inner, columns)
                    self.assertEqual(len(template.result.runtime["direct_panels"]), 1)
                    actual = runtime.invoke(
                        template, template.constant_image(pack_matrix_b(weight)), source)
                    np.testing.assert_array_equal(
                        actual, source.astype(np.int32) @ weight.astype(np.int32))

    def test_prefill_column_blocks_preserve_per_channel_scaling(self) -> None:
        source = np.linspace(-2, 3, 16 * 19, dtype=np.float32).reshape(16, 19)
        weight = np.linspace(-1.5, 2.5, 72 * 19, dtype=np.float32).reshape(72, 19)
        expected = NumpyInt8Linear().linear(source, weight)
        with CModelInt8Linear(verify=True) as backend:
            actual = backend.linear(source, weight)
            self.assertEqual(backend.matrix_invocations, 1)
            self.assertTrue(backend.templates.get(16, 19, 72).result.runtime["direct_panels"])
        np.testing.assert_array_equal(actual, expected)

    def test_relax_template_runs_through_driver_and_cmodel(self) -> None:
        source = np.arange(32, dtype=np.int8).reshape(2, 16) - 8
        weight = (
            (np.arange(16 * 8, dtype=np.int32) % 17) - 8
        ).astype(np.int8).reshape(16, 8)
        template = RelaxMatmulTemplates().get(2, 16, 8)
        constants = template.constant_image(pack_matrix_b(weight))
        with CModelRuntime() as runtime:
            actual = runtime.invoke(template, constants, source)
            counters = runtime.counters()
        expected = source.astype(np.int32) @ weight.astype(np.int32)
        np.testing.assert_array_equal(actual, expected)
        self.assertGreater(counters["submitted_bursts"], 0)
        self.assertGreater(counters["matrix_mac_active_cycles"], 0)

    def test_complete_linear_uses_one_runtime_invocation(self) -> None:
        source = np.linspace(-2.0, 3.0, 64, dtype=np.float32).reshape(2, 32)
        weight = np.linspace(-1.5, 2.5, 32 * 8, dtype=np.float32).reshape(8, 32)
        reference_backend = NumpyInt8Linear()
        expected = reference_backend.linear(source, weight)
        with CModelInt8Linear(verify=True) as backend:
            actual = backend.linear(source, weight)
            metrics = backend.metrics()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(metrics["linear_calls"], 1)
        self.assertEqual(metrics["matrix_invocations"], 1)
        self.assertEqual(metrics["runtime_invocations"], 1)

    def test_linear_k_groups_preserve_cmodel_reference(self) -> None:
        source = np.linspace(-3.0, 2.0, 2 * 48, dtype=np.float32).reshape(2, 48)
        weight = np.linspace(-2.0, 4.0, 48 * 8, dtype=np.float32).reshape(8, 48)
        expected = NumpyInt8Linear(bits=4, group_size=16).linear(source, weight)
        with CModelInt8Linear(bits=4, group_size=16, verify=True) as backend:
            actual = backend.linear(source, weight)
            metrics = backend.metrics()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(metrics["matrix_invocations"], 3)
        self.assertEqual(metrics["quant_group_size"], 16)


if __name__ == "__main__":
    unittest.main()
