#!/usr/bin/env python3
"""Unit checks for fixed-code W4A8 output-aware scale reconstruction."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.tvm_backend.qwen25_w4a8_output_reconstruction import (
    OutputReconstructionError,
    dynamic_a8_group_partials,
    load_reconstruction_corpora,
    parse_args,
    refit_group_scales,
    select_clipping_reconstruction,
)


class OutputReconstructionTests(unittest.TestCase):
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
