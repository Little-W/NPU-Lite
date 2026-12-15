"""Fit fixed-code LM Head group scales on real, held-out AWQ hidden rows.

The teacher retains the checkpoint's tied FP16 head. Features are actual
per-token A8 integer group dots against unchanged symmetric W4 codes. This
is a calibration candidate, not a declaration of language or RTL acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORMAT = "transformer_npu.qwen25_lm_head_group_reconstruction.v1"


def load_group_scales(path: Path, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Bind a candidate to the exact codebook and original scales."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        fitted = np.asarray(archive["scales"], dtype=np.float32)
    expected_codes = hashlib.sha256(np.ascontiguousarray(codes).tobytes()).hexdigest()
    expected_scales = hashlib.sha256(np.ascontiguousarray(scales, dtype="<f4").tobytes()).hexdigest()
    metrics = metadata.get("metrics", {})
    if (metadata.get("format") != FORMAT or metadata.get("group_size") != 128
            or metadata.get("codes_sha256") != expected_codes
            or metadata.get("base_scales_sha256") != expected_scales
            or fitted.shape != scales.shape or not np.all(np.isfinite(fitted))
            or np.any(fitted <= 0) or int(metadata.get("heldout_rows", 0)) < 2
            or not (0 <= metrics.get("heldout_squared_error_after", -1)
                    < metrics.get("heldout_squared_error_before", -1))):
        raise ValueError("LM Head group profile failed codebook/held-out checks")
    return np.ascontiguousarray(fitted)


def fit_group_ratios(train: np.ndarray, target: np.ndarray,
                     heldout: np.ndarray, heldout_target: np.ndarray,
                     *, ridge: float, maximum_ratio: float,
                     ridge_candidates: tuple[float, ...] | list[float] | None = None,
                     row_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Fit [row, group, column] features; keep only FP32-verified held-out improvements.

    When ``ridge_candidates`` is provided, solves each candidate ridge and selects
    per-column the candidate minimizing held-out squared error after FP32 rounding.
    Optional ``row_weights`` enables probability/top-k weighted least squares.
    """
    f = np.asarray(train, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    h = np.asarray(heldout, dtype=np.float64)
    hy = np.asarray(heldout_target, dtype=np.float64)
    candidates = tuple(float(c) for c in (ridge_candidates if ridge_candidates is not None else (ridge,)))
    if (f.ndim != 3 or h.ndim != 3 or f.shape[1:] != h.shape[1:]
            or y.shape != (f.shape[0], f.shape[2])
            or hy.shape != (h.shape[0], h.shape[2])
            or f.shape[0] < f.shape[1] or h.shape[0] < 2
            or not candidates or any(not math.isfinite(c) or c <= 0 for c in candidates)
            or not math.isfinite(maximum_ratio) or maximum_ratio < 1
            or not all(np.all(np.isfinite(v)) for v in (f, y, h, hy))):
        raise ValueError("invalid reconstruction features or ridge configuration")
    if row_weights is not None:
        w = np.asarray(row_weights, dtype=np.float64)
        if w.shape != (f.shape[0],) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("row_weights must be positive, finite, and match train rows")
        sw = np.sqrt(w)
        f_fit = f * sw[:, None, None]
        y_fit = y * sw[:, None]
    else:
        f_fit = f
        y_fit = y
    # Solve for a ratio near one, rather than shrinking scales towards zero.
    base_gram = np.einsum("rgc,rhc->cgh", f_fit, f_fit)
    base_rhs = np.einsum("rgc,rc->cg", f_fit, y_fit)
    trace_mean = np.trace(base_gram, axis1=1, axis2=2) / f.shape[1]
    before = np.sum((h.sum(axis=1) - hy) ** 2, axis=0)
    best_ratio = np.ones((f.shape[1], f.shape[2]), dtype=np.float32)
    best_after = before.copy()
    groups = f.shape[1]
    diag_idx = np.arange(groups)
    for cand_ridge in candidates:
        gram = base_gram.copy()
        rhs = base_rhs.copy()
        regularizer = np.maximum(trace_mean * cand_ridge, 1e-20)
        gram[:, diag_idx, diag_idx] += regularizer[:, None]
        rhs += regularizer[:, None]
        cand = np.linalg.solve(gram, rhs[..., None])[..., 0].T
        cand = np.clip(cand, 1.0 / maximum_ratio, maximum_ratio).astype(np.float32)
        # Evaluate held-out error on the actual FP32-serialized ratios.
        after = np.sum((np.einsum("rgc,gc->rc", h, cand.astype(np.float64)) - hy) ** 2, axis=0)
        improved = after < np.minimum(best_after, before * (1.0 - 1e-5))
        best_ratio[:, improved] = cand[:, improved]
        best_after = np.where(improved, after, best_after)
    accepted = best_after < before * (1.0 - 1e-5)
    return best_ratio, dict(
        accepted_columns=int(accepted.sum()), columns=f.shape[2],
        heldout_squared_error_before=float(before.sum()),
        heldout_squared_error_after=float(best_after.sum()),
        heldout_target_squared_norm=float(np.sum(hy * hy)),
    )


def token_a8(source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from compiler.tvm_backend.qwen25_matrix_abi_contract import _rtl_reciprocal
    x = np.asarray(source, dtype=np.float32)
    codes = np.empty(x.shape, dtype=np.int8)
    scales = np.empty(x.shape[0], dtype=np.float32)
    for row in range(x.shape[0]):
        maximum = np.max(np.abs(x[row]))
        scale = np.float32(maximum * np.float32(float.fromhex("0x1.020408p-7")))
        scale = max(scale, np.float32(2.0 ** -24))
        scales[row] = scale
        inverse = _rtl_reciprocal(scale)
        codes[row] = np.clip(np.rint(x[row] * inverse), -128, 127).astype(np.int8)
    return codes, scales


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows-per-sample", type=int, default=16)
    p.add_argument("--max-sequence-tokens", type=int, default=256)
    p.add_argument("--heldout-samples", type=int, default=2)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--maximum-ratio", type=float, default=1.25)
    args = p.parse_args()
    if min(args.rows_per_sample, args.max_sequence_tokens, args.threads, args.heldout_samples) < 1:
        p.error("row, sequence, thread and held-out counts must be positive")
    import torch
    from transformers import AutoTokenizer
    from compiler.examples.qwen3_int8.chat_python_worker import load_awq_model
    from compiler.examples.qwen3_int8.run import chat_template_token_ids
    from compiler.tvm_backend.qwen25_awq_compositor import quantize_dense_symmetric_w4
    torch.set_num_threads(args.threads)
    document = json.loads(args.corpus.read_text(encoding="utf-8"))
    samples = document["samples"]
    if len(samples) < args.heldout_samples + 2:
        p.error("need distinct training and held-out conversations")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model = load_awq_model(args.checkpoint, torch, torch.device("cpu"), dtype=torch.float32)
    rows, split = [], []
    with torch.inference_mode():
        for index, messages in enumerate(samples):
            ids = chat_template_token_ids(tokenizer, messages, enable_thinking=False)
            ids = ids[-args.max_sequence_tokens:]
            result = model.model(input_ids=torch.tensor([ids]), use_cache=False, return_dict=True)
            positions = np.unique(np.linspace(0, len(ids)-1, min(args.rows_per_sample, len(ids)), dtype=int))
            rows.append(result.last_hidden_state[0, positions].float().cpu().numpy().copy())
            split.extend([index >= len(samples)-args.heldout_samples] * len(positions))
            print(json.dumps(dict(sample=index, rows=len(positions), heldout=split[-1])), flush=True)
        dense = model.lm_head.weight.detach().cpu().numpy().astype(np.float16)
    del model
    x = np.concatenate(rows).astype(np.float32)
    heldout = np.asarray(split, dtype=bool)
    codes_a, scales_a = token_a8(x)
    weights = quantize_dense_symmetric_w4(dense, group_size=128, shared_output_columns=1)
    scales = weights.scales.astype(np.float32)
    groups, columns = scales.shape
    fitted = scales.copy()
    totals = dict(accepted_columns=0, columns=0, heldout_squared_error_before=0.0,
                  heldout_squared_error_after=0.0, heldout_target_squared_norm=0.0)
    for start in range(0, columns, 1024):
        stop = min(columns, start+1024)
        features = np.empty((x.shape[0], groups, stop-start), dtype=np.float32)
        for g in range(groups):
            lo, hi = g*128, (g+1)*128
            centered = (weights.codes[lo:hi, start:stop].astype(np.int32)
                        - weights.zero_points[g, start:stop].astype(np.int32))
            # Each integer dot is below 2^24: FP32 BLAS is exact for these
            # integer products/sums. Check an independent integer column.
            partial = codes_a[:, lo:hi].astype(np.float32) @ centered.astype(np.float32)
            if not np.array_equal(partial[:, 0], codes_a[:, lo:hi].astype(np.int64) @ centered[:, 0].astype(np.int64)):
                raise RuntimeError("A8 partial-sum feature differs from integer dot")
            features[:, g] = partial * scales[g, start:stop][None, :] * scales_a[:, None]
        target = x @ dense[start:stop].astype(np.float32).T
        ratios, metrics = fit_group_ratios(features[~heldout], target[~heldout],
                                          features[heldout], target[heldout],
                                          ridge=args.ridge, maximum_ratio=args.maximum_ratio)
        fitted[:, start:stop] *= ratios
        for key in totals:
            totals[key] += metrics[key]
        if start % 16384 == 0:
            print(json.dumps(dict(columns_done=stop, **totals)), flush=True)
    totals["heldout_relative_l2_before"] = math.sqrt(totals["heldout_squared_error_before"] / totals["heldout_target_squared_norm"])
    totals["heldout_relative_l2_after"] = math.sqrt(totals["heldout_squared_error_after"] / totals["heldout_target_squared_norm"])
    metadata = dict(format=FORMAT, group_size=128, vocab_size=columns,
                    codes_sha256=hashlib.sha256(weights.codes.tobytes()).hexdigest(),
                    base_scales_sha256=hashlib.sha256(np.ascontiguousarray(scales, dtype="<f4").tobytes()).hexdigest(),
                    corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
                    train_rows=int((~heldout).sum()), heldout_rows=int(heldout.sum()),
                    calibration_max_sequence_tokens=args.max_sequence_tokens,
                    activation="per-token dynamic A8; real integer partial sums",
                    ridge=args.ridge, maximum_ratio=args.maximum_ratio,
                    metrics=totals, language_acceptance=False, rtl_acceptance=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, metadata_json=np.asarray(json.dumps(metadata)), scales=fitted)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    np.savez_compressed(args.output.with_suffix(".rows.npz"), hidden_rows=x, heldout=heldout)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
