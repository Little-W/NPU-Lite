#!/usr/bin/env python3
"""Reproducible local quantization accuracy benchmark for Transformer_NPU.

Evaluates the full quantization chain without requiring external LLM weights:
  1. Decoder W4A8 + per-token Dynamic A8 (baseline alpha=1.0, optimal clipping
     + group-scale reconstruction, and Dual A8 residual encoding).
  2. Dual A8 residual edge cases (pass-0 clipping interaction & duplicate-bias
     FP32 cancellation vs bias-free second pass).
  3. LM Head W4 / W8 + per-column scales + Direct/MQR3 vs MQR4 wide accum +
     INT8/INT16 logits output + group-scale reconstruction.
  4. QFR1 (approx reciprocal) vs QFR2 (exact integer division) static logits
     requantization and MQR3 ultra-compact multiplier packing precision.

Metrics reported:
  - Logits KL divergence (teacher || candidate)
  - Top-1 agreement, Top-5 & Top-32 intersection
  - RMSE, SQNR (dB), Max Absolute Error, and Saturation Ratio
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _extra in (str(ROOT), str(ROOT / "compiler/traditional"), str(ROOT / "compiler/examples/qwen3_int8")):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

from compiler.examples.qwen3_int8.export_awq_cpu_package import (  # noqa: E402
    INT8_TO_INT16_SCALE,
    _w8_head_as_w4_pair,
)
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
    matrix_fixed_point,
    pack_matrix_ultra_compact_requant_record,
)
from compiler.tvm_backend.qwen25_matrix_abi_contract import (  # noqa: E402
    MINIMUM_A8_SCALE,
    _matrix_fixed_point,
    _round_shift_nearest_even,
    _rtl_reciprocal,
    token_dynamic_w4a8_matrix,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(
        logits.astype(np.float64), axis=-1, keepdims=True
    )
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _kl_divergence(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    p = _softmax(ref_logits)
    q = np.clip(_softmax(cand_logits), 1e-30, 1.0)
    p_safe = np.clip(p, 1e-30, 1.0)
    kl = np.sum(p * (np.log(p_safe) - np.log(q)), axis=-1)
    return float(np.mean(kl))


def _topk_metrics(
    ref_logits: np.ndarray, cand_logits: np.ndarray
) -> dict[str, float]:
    rows = ref_logits.shape[0]
    top1_hits = 0
    top5_inter = []
    top32_inter = []
    k5 = min(5, ref_logits.shape[1])
    k32 = min(32, ref_logits.shape[1])
    for r in range(rows):
        ref_order = np.argsort(-ref_logits[r], kind="stable")
        cand_order = np.argsort(-cand_logits[r], kind="stable")
        if int(ref_order[0]) == int(cand_order[0]):
            top1_hits += 1
        top5_inter.append(
            len(set(ref_order[:k5].tolist()) & set(cand_order[:k5].tolist()))
        )
        top32_inter.append(
            len(set(ref_order[:k32].tolist()) & set(cand_order[:k32].tolist()))
        )
    return {
        "top1_match": float(top1_hits / rows),
        "top5_intersection": float(np.mean(top5_inter)),
        "top32_intersection": float(np.mean(top32_inter)),
    }


def _tensor_metrics(
    ref: np.ndarray,
    cand: np.ndarray,
    *,
    saturation_ratio: float = 0.0,
    is_logits: bool = False,
) -> dict[str, float]:
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cand, dtype=np.float64)
    diff = c - r
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    sig_power = float(np.mean(r * r))
    sqnr_db = 10.0 * math.log10(max(sig_power, 1e-30) / max(mse, 1e-30))
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(
        np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-30)
    )
    out: dict[str, float] = {
        "rmse": rmse,
        "sqnr_db": sqnr_db,
        "rel_l2": rel_l2,
        "max_abs_err": max_abs,
        "sat_ratio": float(saturation_ratio),
    }
    if is_logits:
        out["kl_div"] = _kl_divergence(r, c)
        out.update(_topk_metrics(r, c))
    return out


def _hardware_dynamic_a8_residual(
    source: np.ndarray, clipping_ratio: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact hardware DYNAMIC_A8 + FMA(q0, -s0, x) residual."""
    x = np.asarray(source, dtype=np.float32)
    rows, inner = x.shape
    codes = np.empty((rows, inner), dtype=np.int8)
    scales = np.empty(rows, dtype=np.float32)
    residual = np.empty((rows, inner), dtype=np.float32)
    for r in range(rows):
        clipped = np.float32(
            np.max(np.abs(x[r])) * np.float32(clipping_ratio)
        )
        scaled = np.float32(
            clipped * np.float32(float.fromhex("0x1.020408p-7"))
        )
        floored = scaled < MINIMUM_A8_SCALE
        pub = np.float32(MINIMUM_A8_SCALE) if floored else scaled
        scales[r] = pub
        inv = np.float32(2.0**24) if floored else _rtl_reciprocal(pub)
        q = np.clip(
            np.rint(np.asarray(x[r] * inv, dtype=np.float32)), -128.0, 127.0
        ).astype(np.int8)
        codes[r] = q
        # Mirror IEEE binary32 FMA(float(q0), -s0, x) via libm fmaf
        _libm = ctypes.CDLL("libm.so.6")
        _libm.fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
        _libm.fmaf.restype = ctypes.c_float
        residual[r] = np.asarray(
            [
                np.float32(_libm.fmaf(float(int(q[i])), -float(pub), float(x[r, i])))
                for i in range(inner)
            ],
            dtype=np.float32,
        )
    return codes, scales, residual


def _qfr2_exact_requant(
    values: np.ndarray, scale: float, *, bits: int
) -> tuple[np.ndarray, float]:
    """Exact integer QFR2 restoring-division requantizer matching npu_exact_requant.h."""
    x_arr = np.asarray(values, dtype=np.float32)
    s_f32 = np.float32(scale)
    s_bits = struct.unpack("<I", struct.pack("<f", float(s_f32)))[0]
    es = (s_bits >> 23) & 0xFF
    ms = (s_bits & 0x7FFFFF) | (0x800000 if es else 0)
    ds = 0
    while (ms & 0x800000) == 0:
        ms <<= 1
        ds += 1
    qmin, qmax = (-32768, 32767) if bits == 16 else (-128, 127)
    flat = x_arr.reshape(-1)
    out = np.empty(flat.shape, dtype=np.int32)
    sat = 0
    for idx, val in enumerate(flat):
        xb = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        ex = (xb >> 23) & 0xFF
        mx = (xb & 0x7FFFFF) | (0x800000 if ex else 0)
        if mx == 0:
            code = 0
        else:
            dx = 0
            while (mx & 0x800000) == 0:
                mx <<= 1
                dx += 1
            delta = (ex if ex else 1) - dx - (es if es else 1) + ds
            if delta < -1:
                mag = 0
            elif delta >= 17:
                mag = 1 << 20
            else:
                rem = mx << (delta if delta > 0 else 0)
                div = ms << (1 if delta == -1 else 0)
                q = 0
                for bit in range(16, -1, -1):
                    d_shift = div << bit
                    if rem >= d_shift:
                        rem -= d_shift
                        q |= 1 << bit
                if (rem * 2 > div) or (rem * 2 == div and (q & 1)):
                    q += 1
                mag = q
            code = -mag if (xb >> 31) else mag
        if code < qmin:
            code = qmin
            sat += 1
        elif code > qmax:
            code = qmax
            sat += 1
        out[idx] = code
    deq = (out.reshape(x_arr.shape).astype(np.float32) * s_f32).astype(np.float32)
    return deq, float(sat / flat.size)


def _qfr1_approx_requant(
    values: np.ndarray, scale: float, *, bits: int
) -> tuple[np.ndarray, float]:
    """Legacy QFR1 approximate-reciprocal requantizer."""
    x_arr = np.asarray(values, dtype=np.float32)
    s_f32 = np.float32(scale)
    inv = _rtl_reciprocal(s_f32)
    qmin, qmax = (-32768, 32767) if bits == 16 else (-128, 127)
    raw = np.rint(np.asarray(x_arr * inv, dtype=np.float32))
    sat = float(np.mean((raw < qmin) | (raw > qmax)))
    codes = np.clip(raw, qmin, qmax).astype(np.int32)
    return (codes.astype(np.float32) * s_f32).astype(np.float32), sat


def _direct_mqr3_per_group_w4a8(
    inputs: np.ndarray,
    codes: np.ndarray,
    zero_points: np.ndarray,
    weight_scales: np.ndarray,
    *,
    group_size: int,
    activation_scale: float,
    output_scale: float,
    output_dtype: str = "int16",
) -> tuple[np.ndarray, float]:
    """Mirror Direct/MQR3 per-group rounding & saturation (docs/LMHead §5)."""
    x = np.asarray(inputs, dtype=np.float32)
    rows, inner = x.shape
    groups, cols = weight_scales.shape
    qmin, qmax = (-32768, 32767) if output_dtype == "int16" else (-128, 127)
    a_codes = np.clip(
        np.rint(x / np.float32(activation_scale)), -128, 127
    ).astype(np.int64)
    centered = codes.astype(np.int64) - np.repeat(
        zero_points.astype(np.int64), group_size, axis=0
    )
    out = np.zeros((rows, cols), dtype=np.int64)
    sat_events = 0
    for g in range(groups):
        lo, hi = g * group_size, (g + 1) * group_size
        partials = a_codes[:, lo:hi] @ centered[lo:hi, :]
        for c in range(cols):
            real_m = float(activation_scale) * float(weight_scales[g, c]) / float(output_scale)
            mult, shift = _matrix_fixed_point(real_m)
            for r in range(rows):
                term = _round_shift_nearest_even(int(partials[r, c]) * mult, shift)
                nxt = int(out[r, c]) + term
                if nxt < qmin:
                    nxt = qmin
                    sat_events += 1
                elif nxt > qmax:
                    nxt = qmax
                    sat_events += 1
                out[r, c] = nxt
    deq = (out.astype(np.float32) * np.float32(output_scale)).astype(np.float32)
    return deq, float(sat_events / (rows * cols * groups))


def bench_decoder_w4a8(seed: int = 2026) -> dict[str, Any]:
    """Benchmark Decoder W4A8 + Dynamic A8 + Dual A8 + Clipping + Bias."""
    rng = np.random.default_rng(seed)
    rows_train, rows_eval = 48, 24
    inner, cols, group_size = 512, 128, 128
    groups = inner // group_size

    # Realistic AWQ W4 weights (affine group-128) + Qwen2.5-like large QKV bias
    codes = rng.integers(0, 16, size=(inner, cols), dtype=np.uint8)
    zero_points = rng.integers(6, 10, size=(groups, cols), dtype=np.uint8)
    scales = rng.uniform(0.008, 0.045, size=(groups, cols)).astype(np.float32)
    bias = rng.normal(0.0, 18.0, size=(cols,)).astype(np.float16).astype(np.float32)
    centered = codes.astype(np.float64) - np.repeat(
        zero_points.astype(np.float64), group_size, axis=0
    )
    w_dense = (centered * np.repeat(scales.astype(np.float64), group_size, axis=0)).astype(
        np.float32
    )

    # Heavy-tailed LLM activations (Gaussian bulk + 1.5% outlier channels 8x-14x)
    def sample_acts(n_rows: int) -> np.ndarray:
        x = rng.normal(0.0, 0.85, size=(n_rows, inner)).astype(np.float32)
        outlier_idx = np.array([7, 41, 133, 219, 311, 405, 477, 503])
        signs = rng.choice([-1.0, 1.0], size=(n_rows, len(outlier_idx)))
        mags = rng.uniform(7.5, 13.5, size=(n_rows, len(outlier_idx)))
        x[:, outlier_idx] = (signs * mags).astype(np.float32)
        return x

    x_train = sample_acts(rows_train)
    x_eval = sample_acts(rows_eval)
    y_train_nobias = (x_train.astype(np.float64) @ w_dense.astype(np.float64)).astype(
        np.float32
    )
    y_eval = (
        x_eval.astype(np.float64) @ w_dense.astype(np.float64)
        + bias.astype(np.float64)[None, :]
    ).astype(np.float32)
    y_eval_nobias = (x_eval.astype(np.float64) @ w_dense.astype(np.float64)).astype(
        np.float32
    )

    results: dict[str, Any] = {}

    # 1. Baseline: Single Dynamic A8 (alpha=1.0)
    y_base, trace_base = token_dynamic_w4a8_matrix(
        x_eval, codes, zero_points, scales, group_size=group_size,
        clipping_ratio=1.0, bias=bias,
    )
    sat_base = float(np.mean(np.abs(trace_base.activation_codes) >= 127))
    results["single_a8_baseline_alpha1.0"] = _tensor_metrics(
        y_eval, y_base, saturation_ratio=sat_base
    )

    # 2. Optimal A8 clipping + group-scale reconstruction (held-out search)
    clip_candidates = (1.0, 0.90, 0.80, 0.70, 0.60, 0.50)
    fitted_scales, clip_sel = out_reconst.select_clipping_reconstruction(
        x_train, y_train_nobias, x_eval[:12], y_eval_nobias[:12],
        codes=codes, zero_points=zero_points, original_scales=scales,
        group_size=group_size, clipping_candidates=clip_candidates,
        ridge=0.01, minimum_ratio=0.8, maximum_ratio=1.25,
        maximum_baseline_relative_l2=10.0, require_improvement=False, bias=None,
    )
    best_alpha = float(clip_sel["activation_clipping_ratio"])
    y_clip_fit, trace_clip = token_dynamic_w4a8_matrix(
        x_eval, codes, zero_points, fitted_scales, group_size=group_size,
        clipping_ratio=best_alpha, bias=bias,
    )
    sat_clip = float(np.mean(np.abs(trace_clip.activation_codes) >= 127))
    results["single_a8_clip_and_refit"] = _tensor_metrics(
        y_eval, y_clip_fit, saturation_ratio=sat_clip
    ) | {"selected_alpha": best_alpha}

    # 3. Dual A8 (alpha=1.0, legacy duplicate-bias add-then-subtract)
    _, _, res1 = _hardware_dynamic_a8_residual(x_eval, 1.0)
    y_p1_with_bias, trace_p1 = token_dynamic_w4a8_matrix(
        res1, codes, zero_points, scales, group_size=group_size,
        clipping_ratio=1.0, bias=bias,
    )
    y_dual_dup_bias = (
        y_base.astype(np.float32)
        + (y_p1_with_bias.astype(np.float32) - bias[None, :])
    ).astype(np.float32)
    results["dual_a8_alpha1.0_dup_bias"] = _tensor_metrics(
        y_eval, y_dual_dup_bias,
        saturation_ratio=float(np.mean(np.abs(trace_p1.activation_codes) >= 127)),
    )

    # 4. Dual A8 (alpha=1.0, clean bias-free pass 1)
    y_p1_clean, _ = token_dynamic_w4a8_matrix(
        res1, codes, zero_points, scales, group_size=group_size,
        clipping_ratio=1.0, bias=None,
    )
    y_dual_clean = (y_base.astype(np.float32) + y_p1_clean.astype(np.float32)).astype(
        np.float32
    )
    results["dual_a8_alpha1.0_bias_free_p1"] = _tensor_metrics(
        y_eval, y_dual_clean,
        saturation_ratio=float(np.mean(np.abs(trace_p1.activation_codes) >= 127)),
    )

    # 5. Dual A8 clipping trap (alpha=0.60 on pass 0 & pass 1)
    y_p0_clip, _ = token_dynamic_w4a8_matrix(
        x_eval, codes, zero_points, scales, group_size=group_size,
        clipping_ratio=0.60, bias=bias,
    )
    _, _, res_clip = _hardware_dynamic_a8_residual(x_eval, 0.60)
    y_p1_clip, trace_p1_clip = token_dynamic_w4a8_matrix(
        res_clip, codes, zero_points, scales, group_size=group_size,
        clipping_ratio=0.60, bias=None,
    )
    y_dual_clipped = (y_p0_clip + y_p1_clip).astype(np.float32)
    results["dual_a8_clipping_trap_alpha0.60"] = _tensor_metrics(
        y_eval, y_dual_clipped,
        saturation_ratio=float(np.mean(np.abs(trace_p1_clip.activation_codes) >= 127)),
    )

    # Isolate bias cancellation error directly on tiny residual output y_p1
    results["dual_a8_pass1_bias_cancellation_diff"] = _tensor_metrics(
        y_p1_clean, (y_p1_with_bias - bias[None, :]).astype(np.float32)
    )


    # 6. Extreme single-channel outlier (35x) on Single-Pass A8:
    #    compare unclipped alpha=1.0 vs estimate_optimal_a8_clipping_ratio
    if hasattr(out_reconst, "estimate_optimal_a8_clipping_ratio"):
        x_ext = rng.normal(0.0, 0.5, size=(rows_eval, inner)).astype(np.float32)
        x_ext[:, 19] = (rng.choice([-1.0, 1.0], size=rows_eval) * rng.uniform(16.0, 22.0, size=rows_eval)).astype(np.float32)
        y_ext_ref = (x_ext.astype(np.float64) @ w_dense.astype(np.float64) + bias.astype(np.float64)[None, :]).astype(np.float32)
        col_weights = np.sum(w_dense.astype(np.float64) ** 2, axis=1)
        opt_alpha, _ = out_reconst.estimate_optimal_a8_clipping_ratio(
            x_ext, residual_passes=1, channel_weights=col_weights,
        )
        y_ext_unclip, tr_u = token_dynamic_w4a8_matrix(
            x_ext, codes, zero_points, scales, group_size=group_size,
            clipping_ratio=1.0, bias=bias,
        )
        y_ext_opt, tr_o = token_dynamic_w4a8_matrix(
            x_ext, codes, zero_points, scales, group_size=group_size,
            clipping_ratio=opt_alpha, bias=bias,
        )
        results["single_a8_extreme_outlier_alpha1.0"] = _tensor_metrics(
            y_ext_ref, y_ext_unclip,
            saturation_ratio=float(np.mean(np.abs(tr_u.activation_codes) >= 127)),
        )
        results["single_a8_extreme_outlier_opt_clip"] = _tensor_metrics(
            y_ext_ref, y_ext_opt,
            saturation_ratio=float(np.mean(np.abs(tr_o.activation_codes) >= 127)),
        ) | {"selected_alpha": opt_alpha}

    return results


def bench_lm_head(seed: int = 2027) -> dict[str, Any]:
    """Benchmark LM Head W4/W8 + per-col scale + INT8/INT16 logits + QFR2."""
    rng = np.random.default_rng(seed)
    vocab, hidden, group_size = 512, 512, 128
    rows_train, rows_held, rows_eval = 48, 24, 24

    # Realistic tied FP16 embedding/LM-head weight: asymmetric per-group offsets
    # + Gaussian bulk + occasional outlier weights (common in Qwen2.5 tied embed)
    w = rng.normal(0.0, 0.032, size=(vocab, hidden)).astype(np.float32)
    group_shifts = rng.normal(0.0, 0.012, size=(vocab, hidden // group_size, 1))
    w = (w.reshape(vocab, hidden // group_size, group_size) + group_shifts).reshape(
        vocab, hidden
    )
    outlier_mask = rng.random(w.shape) < 0.008
    w[outlier_mask] *= rng.uniform(3.0, 5.5, size=int(outlier_mask.sum()))
    w_fp16 = w.astype(np.float16)
    w_ref = w_fp16.astype(np.float32)

    # Realistic post-RMSNorm hidden vectors with directional alignment to produce
    # realistic peaked logits (std ~ 3-5, top-1/top-2 gap ~ 0.1-2.0)
    def sample_hidden(n_rows: int) -> np.ndarray:
        h = rng.normal(0.0, 2.2, size=(n_rows, hidden)).astype(np.float32)
        # Inject realistic dominant token directions so softmax is sharp like LLM
        chosen = rng.integers(0, vocab, size=(n_rows, 3))
        for r in range(n_rows):
            h[r] += 5.0 * w_ref[chosen[r, 0]] / max(float(np.linalg.norm(w_ref[chosen[r, 0]])), 1e-6)
            h[r] += 3.8 * w_ref[chosen[r, 1]] / max(float(np.linalg.norm(w_ref[chosen[r, 1]])), 1e-6)
            h[r] += 2.6 * w_ref[chosen[r, 2]] / max(float(np.linalg.norm(w_ref[chosen[r, 2]])), 1e-6)
        return h

    h_train = sample_hidden(rows_train)
    h_held = sample_hidden(rows_held)
    h_eval = sample_hidden(rows_eval)

    logits_train = (h_train.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)
    logits_held = (h_held.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)
    logits_eval = (h_eval.astype(np.float64) @ w_ref.astype(np.float64).T).astype(np.float32)

    # Calibrated static output scales (headroom 1.05 as in qwen25_w4a8_calibration.py)
    calib_absmax = float(np.max(np.abs(logits_train)))
    s8_logits = float(np.float32(calib_absmax * 1.05 / 127.0))
    s16_logits = float(np.float32(s8_logits * INT8_TO_INT16_SCALE))
    s8_act = float(np.float32(float(np.max(np.abs(h_train))) * 1.05 / 127.0))

    results: dict[str, Any] = {}

    # 1. Baseline: W4 symmetric absmax + Direct/MQR3 per-group rounding + INT8 logits
    w4_sym = compositor.quantize_dense_symmetric_w4(
        w_fp16, group_size=group_size, shared_output_columns=1
    )
    y_mqr3_i8, sat_mqr3_i8 = _direct_mqr3_per_group_w4a8(
        h_eval, w4_sym.codes, w4_sym.zero_points, w4_sym.scales,
        group_size=group_size, activation_scale=s8_act,
        output_scale=s8_logits, output_dtype="int8",
    )
    results["w4_sym_direct_mqr3_int8"] = _tensor_metrics(
        logits_eval, y_mqr3_i8, saturation_ratio=sat_mqr3_i8, is_logits=True
    )

    # 2. W4 symmetric absmax + Direct/MQR3 per-group rounding + INT16 logits
    y_mqr3_i16, sat_mqr3_i16 = _direct_mqr3_per_group_w4a8(
        h_eval, w4_sym.codes, w4_sym.zero_points, w4_sym.scales,
        group_size=group_size, activation_scale=s8_act,
        output_scale=s16_logits, output_dtype="int16",
    )
    results["w4_sym_direct_mqr3_int16"] = _tensor_metrics(
        logits_eval, y_mqr3_i16, saturation_ratio=sat_mqr3_i16, is_logits=True
    )

    # 3. W4 symmetric absmax + MQR4 wide accum + QFR2 INT16 logits
    y_w4_sym_mqr4, _ = token_dynamic_w4a8_matrix(
        h_eval, w4_sym.codes, w4_sym.zero_points, w4_sym.scales.astype(np.float32),
        group_size=group_size, clipping_ratio=1.0,
    )
    y_w4_sym_qfr2, sat_qfr2 = _qfr2_exact_requant(y_w4_sym_mqr4, s16_logits, bits=16)
    results["w4_sym_mqr4_qfr2_int16"] = _tensor_metrics(
        logits_eval, y_w4_sym_qfr2, saturation_ratio=sat_qfr2, is_logits=True
    )

    # 4. W4 symmetric + Group Scale Reconstruction (baseline single-ridge)
    def build_group_features(h_mat: np.ndarray, w_obj: Any) -> np.ndarray:
        a_c, a_s = lm_reconst.token_a8(h_mat)
        groups_cnt = w_obj.scales.shape[0]
        feats = np.empty((h_mat.shape[0], groups_cnt, vocab), dtype=np.float32)
        for g in range(groups_cnt):
            lo, hi = g * group_size, (g + 1) * group_size
            cent = (
                w_obj.codes[lo:hi].astype(np.int32)
                - w_obj.zero_points[g].astype(np.int32)[None, :]
            )
            partial = a_c[:, lo:hi].astype(np.float32) @ cent.astype(np.float32)
            feats[:, g] = partial * w_obj.scales[g].astype(np.float32)[None, :] * a_s[:, None]
        return feats

    f_train_sym = build_group_features(h_train, w4_sym)
    f_held_sym = build_group_features(h_held, w4_sym)
    ratios_sym, _ = lm_reconst.fit_group_ratios(
        f_train_sym, logits_train, f_held_sym, logits_held,
        ridge=0.01, maximum_ratio=1.25,
    )
    y_w4_sym_rec, _ = token_dynamic_w4a8_matrix(
        h_eval, w4_sym.codes, w4_sym.zero_points,
        (w4_sym.scales.astype(np.float32) * ratios_sym).astype(np.float32),
        group_size=group_size, clipping_ratio=1.0,
    )
    y_w4_sym_rec_q, sat_rec = _qfr2_exact_requant(y_w4_sym_rec, s16_logits, bits=16)
    results["w4_sym_group_reconst_mqr4_int16"] = _tensor_metrics(
        logits_eval, y_w4_sym_rec_q, saturation_ratio=sat_rec, is_logits=True
    )

    # 5. Optional: W4 Affine MSE-optimal (if available in compositor)
    if hasattr(compositor, "quantize_dense_affine_w4"):
        w4_aff = compositor.quantize_dense_affine_w4(
            w_fp16, group_size=group_size, shared_output_columns=1, optimize_mse=True
        )
        y_w4_aff_mqr4, _ = token_dynamic_w4a8_matrix(
            h_eval, w4_aff.codes, w4_aff.zero_points, w4_aff.scales.astype(np.float32),
            group_size=group_size, clipping_ratio=1.0,
        )
        y_w4_aff_q, sat_aff = _qfr2_exact_requant(y_w4_aff_mqr4, s16_logits, bits=16)
        results["w4_affine_mse_mqr4_qfr2_int16"] = _tensor_metrics(
            logits_eval, y_w4_aff_q, saturation_ratio=sat_aff, is_logits=True
        )

        # W4 Affine MSE + Multi-Ridge FP32-aware Group Reconstruction
        f_train_aff = build_group_features(h_train, w4_aff)
        f_held_aff = build_group_features(h_held, w4_aff)
        fit_kwargs: dict[str, Any] = dict(ridge=0.01, maximum_ratio=1.25)
        if "ridge_candidates" in lm_reconst.fit_group_ratios.__code__.co_varnames:
            fit_kwargs["ridge_candidates"] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
        ratios_aff, _ = lm_reconst.fit_group_ratios(
            f_train_aff, logits_train, f_held_aff, logits_held, **fit_kwargs
        )
        y_w4_aff_rec, _ = token_dynamic_w4a8_matrix(
            h_eval, w4_aff.codes, w4_aff.zero_points,
            (w4_aff.scales.astype(np.float32) * ratios_aff).astype(np.float32),
            group_size=group_size, clipping_ratio=1.0,
        )
        y_w4_aff_rec_q, sat_aff_rec = _qfr2_exact_requant(y_w4_aff_rec, s16_logits, bits=16)
        results["w4_affine_mse_multiridge_mqr4_int16"] = _tensor_metrics(
            logits_eval, y_w4_aff_rec_q, saturation_ratio=sat_aff_rec, is_logits=True
        )

    # 6. Paired Effective W8 Head + Single A8 vs Dual A8
    w8_pair = _w8_head_as_w4_pair(w_fp16, group_size)
    h_eval_rep = np.concatenate((h_eval, h_eval), axis=1)
    y_w8_s1, _ = token_dynamic_w4a8_matrix(
        h_eval_rep, w8_pair.codes, w8_pair.zero_points,
        w8_pair.scales.astype(np.float32), group_size=group_size, clipping_ratio=1.0,
    )
    y_w8_s1_q, sat_w8_s1 = _qfr2_exact_requant(y_w8_s1, s16_logits, bits=16)
    results["w8_pair_single_a8_mqr4_int16"] = _tensor_metrics(
        logits_eval, y_w8_s1_q, saturation_ratio=sat_w8_s1, is_logits=True
    )

    _, _, h_res = _hardware_dynamic_a8_residual(h_eval, 1.0)
    h_res_rep = np.concatenate((h_res, h_res), axis=1)
    y_w8_p1, _ = token_dynamic_w4a8_matrix(
        h_res_rep, w8_pair.codes, w8_pair.zero_points,
        w8_pair.scales.astype(np.float32), group_size=group_size, clipping_ratio=1.0,
    )
    y_w8_dual = (y_w8_s1 + y_w8_p1).astype(np.float32)
    y_w8_dual_q, sat_w8_dual = _qfr2_exact_requant(y_w8_dual, s16_logits, bits=16)
    results["w8_pair_dual_a8_mqr4_int16"] = _tensor_metrics(
        logits_eval, y_w8_dual_q, saturation_ratio=sat_w8_dual, is_logits=True
    )

    # 7. QFR1 vs QFR2 static requantization directly on FP32 reference logits
    y_qfr1_i16, sat_qfr1_i16 = _qfr1_approx_requant(logits_eval, s16_logits, bits=16)
    y_qfr2_i16, sat_qfr2_i16 = _qfr2_exact_requant(logits_eval, s16_logits, bits=16)
    y_qfr2_i8, sat_qfr2_i8 = _qfr2_exact_requant(logits_eval, s8_logits, bits=8)
    results["qfr1_int16_on_fp32_logits"] = _tensor_metrics(
        logits_eval, y_qfr1_i16, saturation_ratio=sat_qfr1_i16, is_logits=True
    )
    results["qfr2_int16_on_fp32_logits"] = _tensor_metrics(
        logits_eval, y_qfr2_i16, saturation_ratio=sat_qfr2_i16, is_logits=True
    )
    results["qfr2_int8_on_fp32_logits"] = _tensor_metrics(
        logits_eval, y_qfr2_i8, saturation_ratio=sat_qfr2_i8, is_logits=True
    )
    # Count exact code mismatches between QFR1 and QFR2
    qfr1_mismatch = float(np.mean(y_qfr1_i16 != y_qfr2_i16))
    results["qfr1_vs_qfr2_mismatch_rate"] = qfr1_mismatch

    return results


def bench_mqr3_packing() -> dict[str, Any]:
    """Measure MQR3 ultra-compact multiplier rounding accuracy for shift > 38."""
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
    # Construct 16 exact half-way / tie-adjacent multipliers at shift=39 & shift=40
    # where repeated /2 rounding diverges from single-round exact division.
    double_round_errors = 0
    total = 0
    max_lsb_err = 0
    for shift in (39, 40):
        extra = shift - 38
        total_div = 1 << (MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT + extra)
        half = total_div // 2
        # Multipliers right around odd multiples of half (and slightly below)
        base = (1 << 30) + total_div * 17
        test_mults = [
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
            for m in test_mults
        ]
        packed = pack_matrix_ultra_compact_requant_record(header, entries)
        words = struct.unpack("<16I", packed)
        for m, w in zip(test_mults, words, strict=True):
            enc_m = w & ((1 << 22) - 1)
            enc_s = ((w >> 22) & 0xF) + MATRIX_ULTRA_COMPACT_SHIFT_MIN
            assert enc_s == 38
            # Exact single-round nearest-even reference
            q, rem = divmod(m, total_div)
            exact_m = q + int(rem > half or (rem == half and (q & 1) != 0))
            err = abs(enc_m - exact_m)
            if err > 0:
                double_round_errors += 1
            max_lsb_err = max(max_lsb_err, err)
            total += 1
    return {
        "tested_entries_shift_gt_38": total,
        "double_rounding_mismatch_count": double_round_errors,
        "max_encoded_lsb_error": max_lsb_err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = {
        "decoder_w4a8": bench_decoder_w4a8(),
        "lm_head": bench_lm_head(),
        "mqr3_packing": bench_mqr3_packing(),
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== 1. Decoder W4A8 + Dynamic A8 + Dual A8 ===")
    for name, m in report["decoder_w4a8"].items():
        if isinstance(m, dict) and "sqnr_db" in m:
            extra = f" alpha={m['selected_alpha']:.2f}" if "selected_alpha" in m else ""
            print(
                f"  {name:36s} | RMSE={m['rmse']:.6f} | SQNR={m['sqnr_db']:6.2f} dB"
                f" | RelL2={m['rel_l2']:.6f} | MaxAbs={m['max_abs_err']:.6f}"
                f" | Sat={m['sat_ratio']*100:5.2f}%{extra}"
            )

    print("\n=== 2. LM Head W4/W8 + Per-Col Scale + INT8/INT16 Logits + QFR2 ===")
    for name, m in report["lm_head"].items():
        if isinstance(m, dict) and "kl_div" in m:
            print(
                f"  {name:36s} | KL={m['kl_div']:.6f} | Top1={m['top1_match']*100:5.1f}%"
                f" | Top5={m['top5_intersection']:4.2f}/5 | Top32={m['top32_intersection']:5.2f}/32"
                f" | RMSE={m['rmse']:.5f} | SQNR={m['sqnr_db']:5.2f} dB"
                f" | MaxAbs={m['max_abs_err']:.4f} | Sat={m['sat_ratio']*100:4.2f}%"
            )
    print(
        f"  QFR1 vs QFR2 exact code mismatch rate: "
        f"{report['lm_head']['qfr1_vs_qfr2_mismatch_rate']*100:.4f}%"
    )

    print("\n=== 3. MQR3 Ultra-Compact Multiplier Packing (shift > 38) ===")
    p = report["mqr3_packing"]
    print(
        f"  tested={p['tested_entries_shift_gt_38']} "
        f"double_round_mismatches={p['double_rounding_mismatch_count']} "
        f"max_lsb_err={p['max_encoded_lsb_error']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
