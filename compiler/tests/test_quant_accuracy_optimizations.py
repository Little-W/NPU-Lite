"""Unit tests for quantization accuracy optimizations (compiler & ABI contracts)."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _extra in (
    str(ROOT),
    str(ROOT / "compiler/traditional"),
    str(ROOT / "compiler/examples/qwen3_int8"),
):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

from compiler.tvm_backend import qwen25_awq_compositor as compositor  # noqa: E402
from compiler.tvm_backend import (  # noqa: E402
    qwen25_lm_head_group_reconstruction as lm_reconst,
)
from compiler.tvm_backend import (  # noqa: E402
    qwen25_w4a8_output_reconstruction as out_reconst,
)
from compiler.tvm_backend.quantization_contract import (  # noqa: E402
    MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT,
    MATRIX_ULTRA_COMPACT_SHIFT_MIN,
    MatrixRequantEntry,
    MatrixRequantHeader,
    pack_matrix_ultra_compact_requant_record,
)


class QuantAccuracyOptimizationsTest(unittest.TestCase):
    def test_mqr3_ultra_compact_single_round_exactness_for_shift_gt_38(self) -> None:
        header = MatrixRequantHeader(
            output_dtype="int16",
            input_zero_point=0,
            output_zero_point=0,
            activation_min=-32768,
            activation_max=32767,
            group_size=128,
            entry_count=16,
            per_output_channel=True,
        )
        for shift in (39, 40, 41):
            extra = shift - 38
            total_div = 1 << (MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT + extra)
            half = total_div // 2
            base = (1 << 30) + total_div * 11
            mults = [
                base + half - 1,
                base + half,
                base + half + 1,
                base + total_div + half - 1,
                base + total_div + half,
                base + total_div + half + 1,
                base + 2 * total_div + half - 2,
                base + 2 * total_div + half + 2,
            ] * 2
            entries = [
                MatrixRequantEntry(
                    multiplier=m, shift=shift, weight_zero_point=0, weight_sum=0
                )
                for m in mults
            ]
            packed = pack_matrix_ultra_compact_requant_record(header, entries)
            words = struct.unpack("<16I", packed)
            for m, word in zip(mults, words, strict=True):
                enc_m = word & ((1 << 22) - 1)
                enc_s = ((word >> 22) & 0xF) + MATRIX_ULTRA_COMPACT_SHIFT_MIN
                self.assertEqual(enc_s, 38)
                q, rem = divmod(m, total_div)
                exact_m = q + int(rem > half or (rem == half and (q & 1) != 0))
                self.assertEqual(
                    enc_m, exact_m,
                    f"double-rounding error at shift={shift}, mult={m}",
                )

    def test_quantize_dense_affine_w4_improves_mse_and_preserves_abi(self) -> None:
        rng = np.random.default_rng(1234)
        vocab, hidden, group_size = 64, 256, 128
        w = rng.normal(0.0, 0.03, size=(vocab, hidden)).astype(np.float32)
        # Asymmetric group offsets + occasional outliers (typical tied LM Head)
        shifts = rng.normal(0.0, 0.015, size=(vocab, hidden // group_size, 1))
        w = (w.reshape(vocab, hidden // group_size, group_size) + shifts).reshape(
            vocab, hidden
        )
        outliers = rng.random(w.shape) < 0.01
        w[outliers] *= 4.0
        w_fp16 = w.astype(np.float16)

        sym = compositor.quantize_dense_symmetric_w4(
            w_fp16, group_size=group_size, shared_output_columns=1
        )
        aff = compositor.quantize_dense_affine_w4(
            w_fp16, group_size=group_size, shared_output_columns=1, optimize_mse=True
        )

        # Strict hardware ABI checks
        self.assertEqual(aff.codes.shape, sym.codes.shape)
        self.assertEqual(aff.zero_points.shape, sym.zero_points.shape)
        self.assertEqual(aff.scales.shape, sym.scales.shape)
        self.assertEqual(aff.codes.dtype, np.uint8)
        self.assertEqual(aff.zero_points.dtype, np.uint8)
        self.assertTrue(np.all(aff.codes <= 15))
        self.assertTrue(np.all(aff.zero_points <= 15))
        self.assertTrue(np.all(np.isfinite(aff.scales)))
        self.assertTrue(np.all(aff.scales.astype(np.float32) > 0.0))

        # Reconstruct both and verify affine MSE is strictly lower
        def deq(obj: compositor._QuantizedDenseMatrix) -> np.ndarray:
            c = obj.codes.astype(np.float64) - np.repeat(
                obj.zero_points.astype(np.float64), group_size, axis=0
            )
            return (c * np.repeat(obj.scales.astype(np.float32).astype(np.float64), group_size, axis=0)).T

        ref = w_fp16.astype(np.float64)
        mse_sym = float(np.mean((deq(sym) - ref) ** 2))
        mse_aff = float(np.mean((deq(aff) - ref) ** 2))
        self.assertLess(mse_aff, mse_sym * 0.80)

        # Shared output columns support
        aff_shared = compositor.quantize_dense_affine_w4(
            w_fp16, group_size=group_size, shared_output_columns=4, optimize_mse=True
        )
        self.assertEqual(aff_shared.scales.shape, sym.scales.shape)
        for col_start in range(0, vocab, 4):
            block = aff_shared.scales[:, col_start:col_start + 4]
            self.assertTrue(np.all(block == block[:, :1]))

    def test_lm_head_fit_group_ratios_multiridge_and_row_weights(self) -> None:
        rng = np.random.default_rng(5678)
        rows_tr, rows_ho, groups, vocab = 40, 20, 4, 16
        f_tr = rng.normal(0.0, 1.0, size=(rows_tr, groups, vocab)).astype(np.float32)
        f_ho = rng.normal(0.0, 1.0, size=(rows_ho, groups, vocab)).astype(np.float32)
        true_ratios = rng.uniform(0.85, 1.15, size=(groups, vocab)).astype(np.float32)
        y_tr = np.sum(f_tr * true_ratios[None, :, :], axis=1).astype(np.float32)
        y_ho = np.sum(f_ho * true_ratios[None, :, :], axis=1).astype(np.float32)

        row_weights = np.linspace(0.5, 2.0, rows_tr, dtype=np.float64)
        ratios, meta = lm_reconst.fit_group_ratios(
            f_tr, y_tr, f_ho, y_ho,
            ridge=0.01,
            maximum_ratio=1.25,
            ridge_candidates=(1e-4, 1e-2, 1.0),
            row_weights=row_weights,
        )
        self.assertEqual(ratios.shape, (groups, vocab))
        self.assertEqual(ratios.dtype, np.float32)
        self.assertGreater(meta["accepted_columns"], 0)
        # Held-out FP32-serialized MSE must strictly improve over baseline (all-1s)
        base_mse = float(np.mean((np.sum(f_ho, axis=1) - y_ho) ** 2))
        opt_mse = float(np.mean((np.sum(f_ho * ratios[None, :, :], axis=1) - y_ho) ** 2))
        self.assertLess(opt_mse, base_mse * 0.1)

    def test_estimate_optimal_a8_clipping_ratio(self) -> None:
        rng = np.random.default_rng(9012)
        # High-dim activation with 1 extreme outlier channel (down_proj-like)
        x = rng.normal(0.0, 0.4, size=(16, 4096)).astype(np.float32)
        x[:, 0] = 28.0

        # Dual A8 (residual_passes=2) must ALWAYS force alpha=1.0
        alpha_dual, _ = out_reconst.estimate_optimal_a8_clipping_ratio(
            x, residual_passes=2
        )
        self.assertEqual(alpha_dual, 1.0)

        # Single-pass A8 should pick alpha < 1.0 and strictly beat alpha=1.0 MSE
        alpha_single, mse_opt = out_reconst.estimate_optimal_a8_clipping_ratio(
            x, residual_passes=1
        )
        _, mse_unclipped = out_reconst.estimate_optimal_a8_clipping_ratio(
            x, candidate_ratios=(1.0,), residual_passes=1
        )
        self.assertLess(alpha_single, 1.0)
        self.assertLess(mse_opt, mse_unclipped)

        # Channel weights emphasizing the outlier channel should push alpha back up
        weights = np.ones(4096, dtype=np.float64)
        weights[0] = 10000.0
        alpha_weighted, _ = out_reconst.estimate_optimal_a8_clipping_ratio(
            x, residual_passes=1, channel_weights=weights
        )
        self.assertGreater(alpha_weighted, alpha_single)

    def test_export_cli_supports_lm_head_quant_mode(self) -> None:
        from compiler.examples.qwen3_int8 import export_awq_cpu_package as exporter

        old_argv = sys.argv
        try:
            sys.argv = [
                "export_awq_cpu_package.py",
                "--awq-checkpoint", "ckpt",
                "--tokenizer", "tok",
                "--output", "out.bin",
                "--calibration", "cal.json",
                "--composition", "comp.json",
                "--lm-head-quant-mode", "affine_mse",
            ]
            parsed = exporter.parse_args()
            self.assertEqual(parsed.lm_head_quant_mode, "affine_mse")
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
