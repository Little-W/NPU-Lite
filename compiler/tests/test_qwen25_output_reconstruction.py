#!/usr/bin/env python3
"""Unit checks for fixed-code W4A8 output-aware scale reconstruction."""

from __future__ import annotations

import json
import tempfile
import importlib.util
import unittest
from pathlib import Path

import numpy as np

from compiler.tvm_backend.qwen25_w4a8_output_reconstruction import (
    _LinearSamples,
    OutputReconstructionError,
    dynamic_a8_group_partials,
    joint_mlp_block_reconstruction,
    load_reconstruction_corpora,
    parse_args,
    quantized_mlp_block_float,
    quantized_mlp_block_matrix,
    refit_group_scales,
    select_clipping_reconstruction,
)
from compiler.tvm_backend.qwen25_matrix_abi_contract import (
    token_dynamic_w4a8_matrix,
)


class OutputReconstructionTests(unittest.TestCase):
    def test_token_dynamic_matrix_contract_keeps_a8_and_one_final_rounding(self) -> None:
        source = np.asarray([[1.0, -2.0]], dtype=np.float32)
        codes = np.asarray([[10], [5]], dtype=np.uint8)
        zero = np.asarray([[7]], dtype=np.uint8)
        scales = np.asarray([[0.5]], dtype=np.float32)
        result, trace = token_dynamic_w4a8_matrix(
            source, codes, zero, scales, group_size=2,
        )
        # Dynamic per-token A8 uses 2/127 and ties-to-even rounding.  The
        # raw product is 64*3 + (-127)*(-2) = 446 before the W4 scale.
        np.testing.assert_array_equal(trace.activation_codes, [[64, -127]])
        self.assertAlmostEqual(trace.activation_scales[0], 2.0 / 127.0)
        self.assertEqual(result.shape, (1, 1))
        self.assertLess(abs(float(result[0, 0]) - 446.0 * 0.5 * 2.0 / 127.0), 2.0e-3)
        self.assertGreater(trace.output_scales[0], 0.0)

    def test_token_scale_does_not_reencode_static_weight_exponents(self) -> None:
        source = np.asarray([[1.0, -2.0], [2.0, -4.0]], dtype=np.float32)
        result, trace = token_dynamic_w4a8_matrix(
            source, np.asarray([[10], [5]], dtype=np.uint8),
            np.asarray([[7]], dtype=np.uint8),
            np.asarray([[0.5]], dtype=np.float32), group_size=2,
        )
        # 同一个静态 W profile 复用于不同 token；扩大激活仅改变 token
        # scale 与最终输出尺度，不能重新量化每个 A-scale×W-scale。
        np.testing.assert_array_equal(trace.common_shifts, [[31], [31]])
        np.testing.assert_array_equal(trace.activation_codes[0], trace.activation_codes[1])
        np.testing.assert_array_equal(result[1], result[0] * np.float32(2.0))

    def test_token_dynamic_matrix_adds_bias_after_output_normalization(self) -> None:
        source = np.asarray([[1.0, -2.0]], dtype=np.float32)
        codes = np.asarray([[10], [5]], dtype=np.uint8)
        zero = np.asarray([[7]], dtype=np.uint8)
        scales = np.asarray([[0.5]], dtype=np.float32)
        baseline, baseline_trace = token_dynamic_w4a8_matrix(
            source, codes, zero, scales, group_size=2,
        )
        biased, biased_trace = token_dynamic_w4a8_matrix(
            source, codes, zero, scales, group_size=2,
            bias=np.asarray([123.25], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            biased_trace.output_scales, baseline_trace.output_scales,
        )
        np.testing.assert_allclose(
            biased, baseline + np.float32(123.25), rtol=0.0, atol=1.0e-6,
        )

    def test_dynamic_partials_match_centered_awq_contract(self) -> None:
        source = np.asarray([[1.0, -2.0, 3.0, -4.0]], dtype=np.float64)
        codes = np.asarray(
            [[10, 5], [7, 9], [6, 12], [8, 4]], dtype=np.uint8
        )
        zero = np.asarray([[8, 7], [7, 6]], dtype=np.uint8)
        result = dynamic_a8_group_partials(
            source, codes, zero, group_size=2
        )
        scale = 4.0 / 127.0
        activation = np.rint(source / scale)
        expected = np.empty((1, 2, 2), dtype=np.float64)
        for group in range(2):
            first = group * 2
            expected[:, group] = (
                activation[:, first:first + 2]
                @ (codes[first:first + 2].astype(np.float64) - zero[group])
            ) * scale
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=1.0e-12)

    def test_ridge_refit_recovers_known_scales_and_improves_error(self) -> None:
        generator = np.random.default_rng(20260911)
        partials = generator.normal(size=(64, 3, 5))
        expected = np.asarray(
            [[0.15, 0.30, 0.45, 0.60, 0.75],
             [0.20, 0.25, 0.35, 0.55, 0.70],
             [0.10, 0.40, 0.50, 0.65, 0.80]],
            dtype=np.float64,
        )
        targets = np.einsum("rgn,gn->rn", partials, expected)
        baseline = expected * np.asarray([[0.7], [1.2], [0.8]])
        fitted, metrics = refit_group_scales(
            partials, targets, baseline, ridge=1.0e-9,
            minimum_ratio=0.25, maximum_ratio=2.0,
        )
        np.testing.assert_allclose(fitted, expected, rtol=2.0e-5, atol=2.0e-6)
        self.assertLess(metrics["fitted_relative_l2"], 1.0e-5)
        self.assertLess(metrics["fitted_relative_l2"], metrics["baseline_relative_l2"])

    def test_quantized_mlp_block_matches_explicit_three_linear_path(self) -> None:
        source = np.asarray([[0.5, -0.75]], dtype=np.float32)
        gate_codes = np.asarray([[9, 7], [5, 10]], dtype=np.uint8)
        up_codes = np.asarray([[8, 6], [11, 4]], dtype=np.uint8)
        down_codes = np.asarray([[10], [5]], dtype=np.uint8)
        zero = np.asarray([[7, 7]], dtype=np.uint8)
        down_zero = np.asarray([[7]], dtype=np.uint8)
        gate_scale = np.asarray([[0.2, 0.3]], dtype=np.float32)
        up_scale = np.asarray([[0.25, 0.15]], dtype=np.float32)
        down_scale = np.asarray([[0.4]], dtype=np.float32)
        block = quantized_mlp_block_float(
            source,
            gate_codes=gate_codes, gate_zero_points=zero,
            gate_scales=gate_scale, gate_clipping_ratio=1.0,
            up_codes=up_codes, up_zero_points=zero,
            up_scales=up_scale, up_clipping_ratio=1.0,
            down_codes=down_codes, down_zero_points=down_zero,
            down_scales=down_scale, down_clipping_ratio=1.0,
            group_size=2,
        )
        gate = np.einsum(
            "rgn,gn->rn", dynamic_a8_group_partials(
                source, gate_codes, zero, group_size=2,
            ), gate_scale,
        )
        up = np.einsum(
            "rgn,gn->rn", dynamic_a8_group_partials(
                source, up_codes, zero, group_size=2,
            ), up_scale,
        )
        swiglu = gate / (1.0 + np.exp(-gate)) * up
        expected = np.einsum(
            "rgn,gn->rn", dynamic_a8_group_partials(
                swiglu.astype(np.float32), down_codes, down_zero, group_size=2,
            ), down_scale,
        )
        np.testing.assert_allclose(block, expected.astype(np.float32), rtol=0.0, atol=1.0e-6)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is required")
    def test_joint_mlp_scale_fit_improves_held_out_block(self) -> None:
        generator = np.random.default_rng(20260912)
        codes = np.asarray([[11, 5], [4, 10]], dtype=np.uint8)
        zeros = np.asarray([[7, 7]], dtype=np.uint8)
        down_codes = np.asarray([[10], [5]], dtype=np.uint8)
        down_zeros = np.asarray([[7]], dtype=np.uint8)
        base_gate = np.asarray([[0.20, 0.25]], dtype=np.float32)
        base_up = np.asarray([[0.18, 0.16]], dtype=np.float32)
        base_down = np.asarray([[0.22]], dtype=np.float32)
        gate = _LinearSamples("gate", codes, zeros, base_gate, 2)
        up = _LinearSamples("up", codes, zeros, base_up, 2)
        down = _LinearSamples("down", down_codes, down_zeros, base_down, 2)
        desired = {
            "gate": base_gate * np.asarray([[1.10, 0.90]], dtype=np.float32),
            "up": base_up * np.asarray([[0.95, 1.15]], dtype=np.float32),
            "down": base_down * np.asarray([[1.12]], dtype=np.float32),
        }
        train = generator.normal(0.0, 0.7, size=(24, 2)).astype(np.float32)
        validation = generator.normal(0.0, 0.7, size=(12, 2)).astype(np.float32)
        def target(values: np.ndarray) -> np.ndarray:
            return quantized_mlp_block_matrix(
                values,
                gate=gate,
                gate_scales=desired["gate"], gate_clipping_ratio=1.0,
                up=up,
                up_scales=desired["up"], up_clipping_ratio=1.0,
                down=down,
                down_scales=desired["down"], down_clipping_ratio=1.0,
            )
        _, metrics = joint_mlp_block_reconstruction(
            train, target(train), validation, target(validation),
            gate=gate, up=up, down=down,
            initial_scales={"gate": base_gate, "up": base_up, "down": base_down},
            clipping_ratios={"gate": 1.0, "up": 1.0, "down": 1.0},
            minimum_ratio=0.75, maximum_ratio=1.25,
            steps=24, learning_rate=0.08, regularization=0.0,
        )
        self.assertLess(metrics["joint_relative_l2"], metrics["independent_relative_l2"])
        self.assertEqual(metrics["acceptance_contract"], "exact_matrix_dynamic_int16")

    def test_invalid_clipping_ratio_is_rejected(self) -> None:
        with self.assertRaises(OutputReconstructionError):
            dynamic_a8_group_partials(
                np.ones((1, 2)), np.ones((2, 1)), np.zeros((1, 1)),
                group_size=2, clipping_ratio=1.01,
            )

    def test_held_out_clipping_search_selects_projection_local_alpha(self) -> None:
        generator = np.random.default_rng(20260912)
        inputs = generator.normal(size=(24, 4))
        # Make clipping observable: each row contains a large but differently
        # located outlier, so a group scale cannot absorb the changed A8 codes.
        inputs[:, 0] *= 12.0
        inputs[::2, 1] *= 7.0
        codes = generator.integers(0, 16, size=(4, 3), dtype=np.uint8)
        zeros = generator.integers(4, 12, size=(2, 3), dtype=np.uint8)
        expected = generator.uniform(0.05, 0.25, size=(2, 3))
        teacher = np.einsum(
            "rgn,gn->rn",
            dynamic_a8_group_partials(
                inputs, codes, zeros, group_size=2, clipping_ratio=0.85,
            ),
            expected,
        )
        _, selected = select_clipping_reconstruction(
            inputs[:16], teacher[:16], inputs[16:], teacher[16:], codes, zeros,
            expected * 0.8, group_size=2, clipping_candidates=(1.0, 0.85),
            ridge=1.0e-9, minimum_ratio=0.25, maximum_ratio=2.0,
            maximum_baseline_relative_l2=1.0, require_improvement=True,
        )
        self.assertEqual(selected["activation_clipping_ratio"], 0.85)
        self.assertTrue(selected["accepted"])
        self.assertLess(
            selected["validation"]["fitted_relative_l2"],
            selected["validation"]["baseline_relative_l2"],
        )
        self.assertTrue(selected["runtime_checked"])
        self.assertIn("runtime_fitted_relative_l2", selected["validation"])

    def test_reconstruction_removes_linear_bias_before_scale_fit(self) -> None:
        generator = np.random.default_rng(20260912)
        inputs = generator.normal(size=(32, 4)).astype(np.float32)
        codes = generator.integers(0, 16, size=(4, 3), dtype=np.uint8)
        zeros = generator.integers(4, 12, size=(2, 3), dtype=np.uint8)
        desired = generator.uniform(0.04, 0.18, size=(2, 3)).astype(np.float32)
        bias = np.asarray([7.0, -5.0, 3.5], dtype=np.float32)
        teacher = np.einsum(
            "rgn,gn->rn",
            dynamic_a8_group_partials(inputs, codes, zeros, group_size=2),
            desired,
        ).astype(np.float32) + bias[np.newaxis, :]
        fitted, selected = select_clipping_reconstruction(
            inputs[:24], teacher[:24], inputs[24:], teacher[24:], codes, zeros,
            desired * 0.85, group_size=2, clipping_candidates=(1.0,),
            ridge=1.0e-9, minimum_ratio=0.5, maximum_ratio=1.5,
            maximum_baseline_relative_l2=1.0, require_improvement=True,
            bias=bias,
        )
        np.testing.assert_allclose(fitted, desired, rtol=3.0e-4, atol=3.0e-5)
        self.assertTrue(selected["accepted"])
        self.assertLess(
            selected["validation"]["runtime_fitted_relative_l2"],
            selected["validation"]["runtime_baseline_relative_l2"],
        )

    def test_persistent_oracle_becomes_prefix_calibration_samples(self) -> None:
        class Tokenizer:
            def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
                if not skip_special_tokens:
                    raise AssertionError("oracle decode must skip special tokens")
                return "answer-" + "-".join(str(token) for token in ids)

        document = {
            "format": "transformer_npu.qwen25_multiturn_oracle_tokens.v1",
            "turns": [
                {"turn": 1, "prompt": "first", "expected_token_ids": [4, 5]},
                {"turn": 2, "prompt": "second", "expected_token_ids": [6]},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oracle.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            samples, provenance = load_reconstruction_corpora([path], Tokenizer())
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0][-1], {"role": "user", "content": "first"})
        self.assertEqual(samples[1][-2], {"role": "assistant", "content": "answer-4-5"})
        self.assertEqual(samples[1][-1], {"role": "user", "content": "second"})
        self.assertEqual(provenance[0]["kind"], "qwen25_awq_persistent_oracle")

    def test_all_linear_projection_roles_are_accepted(self) -> None:
        arguments = [
            "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
            "--corpus", "corpus.json", "--output", "profile.npz",
            "--report", "profile.json",
        ]
        for projection in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj",
        ):
            arguments.extend(("--projection", projection))
        parsed = parse_args(arguments)
        self.assertEqual(parsed.projection[-1], "mlp.down_proj")
        self.assertEqual(len(parsed.projection), 7)
        self.assertEqual(parsed.maximum_baseline_relative_l2, 0.25)
        self.assertEqual(parsed.clipping_candidates, (1.0,))

    def test_clipping_candidates_parse_and_validate(self) -> None:
        parsed = parse_args([
            "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
            "--corpus", "corpus.json", "--output", "profile.npz",
            "--report", "profile.json", "--clipping-candidate", "0.95",
            "--clipping-candidate", "0.80",
        ])
        self.assertEqual(parsed.clipping_candidates, (0.95, 0.80))
        with self.assertRaises(SystemExit):
            parse_args([
                "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
                "--corpus", "corpus.json", "--output", "profile.npz",
                "--report", "profile.json", "--clipping-candidate", "0",
            ])

    def test_joint_mlp_parameters_parse_and_validate(self) -> None:
        parsed = parse_args([
            "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
            "--corpus", "corpus.json", "--output", "profile.npz",
            "--report", "profile.json", "--joint-mlp-block",
            "--joint-mlp-steps", "3", "--joint-mlp-learning-rate", "0.1",
        ])
        self.assertTrue(parsed.joint_mlp_block)
        self.assertEqual(parsed.joint_mlp_steps, 3)
        with self.assertRaises(SystemExit):
            parse_args([
                "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
                "--corpus", "corpus.json", "--output", "profile.npz",
                "--report", "profile.json", "--joint-mlp-steps", "0",
            ])

    def test_incompatible_baseline_limit_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args([
                "--checkpoint", "checkpoint", "--tokenizer", "tokenizer",
                "--corpus", "corpus.json", "--output", "profile.npz",
                "--report", "profile.json",
                "--maximum-baseline-relative-l2", "0",
            ])


if __name__ == "__main__":
    unittest.main()
