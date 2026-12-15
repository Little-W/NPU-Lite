from __future__ import annotations

import struct
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required")
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_gguf
import lfm2_reference_calibrate


MODEL = (
    ROOT.parent
    / ".work/models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
)


class LFM2ReferenceCalibrationTests(unittest.TestCase):
    def test_symmetric_int8_scale_is_binary32_and_rejects_bad_ranges(self) -> None:
        scale = lfm2_reference_calibrate.symmetric_int8_scale(12.7, 1.05)
        self.assertEqual(scale, struct.unpack("<f", struct.pack("<f", scale))[0])
        self.assertAlmostEqual(scale, 0.105, places=7)
        self.assertGreater(
            lfm2_reference_calibrate.symmetric_int8_scale(0.0, 1.0), 0.0
        )
        for maximum, headroom in ((-1.0, 1.0), (1.0, 0.99), (float("nan"), 1.0)):
            with self.assertRaises(
                lfm2_reference_calibrate.LFM2CalibrationError
            ):
                lfm2_reference_calibrate.symmetric_int8_scale(
                    maximum, headroom
                )

    def test_predict_next_token_uses_the_shared_native_evaluator_without_profile(self) -> None:
        reference = object.__new__(lfm2_reference_calibrate.LFM2Reference)
        with mock.patch.object(
            reference, "_evaluate", return_value=(None, 123)
        ) as evaluate:
            self.assertEqual(
                reference.predict_next_token([1, 2], vocabulary_chunk=64), 123
            )
        evaluate.assert_called_once_with(
            [1, 2], vocabulary_chunk=64, collect_profile=False
        )

    @unittest.skipUnless(MODEL.exists(), "local LFM2.5 GGUF is unavailable")
    def test_vectorized_native_decoders_match_scalar_reference(self) -> None:
        model = lfm2_gguf.read_gguf(MODEL)
        weights = lfm2_reference_calibrate.NativeGGUFWeights(
            MODEL, model, torch.device("cpu")
        )

        q4_name = "blk.0.ffn_gate.weight"
        q4 = weights.q4(q4_name).numpy()
        q4_raw = lfm2_gguf.read_tensor_bytes(MODEL, model, q4_name)
        q4_scale, q4_values = lfm2_gguf.decode_q4_0_block(q4_raw[:18])
        q4_expected = np.asarray(q4_values, dtype=np.float32) * np.float32(
            q4_scale
        )
        np.testing.assert_array_equal(q4[0, :32], q4_expected)

        q6_name = "token_embd.weight"
        first = 17
        q6 = weights.q6_rows(q6_name, first, 2).numpy()
        q6_raw = lfm2_gguf.read_tensor_bytes(MODEL, model, q6_name)
        row_bytes = 4 * 210
        for row in range(2):
            expected: list[float] = []
            row_start = (first + row) * row_bytes
            for block in range(4):
                start = row_start + block * 210
                expected.extend(
                    lfm2_gguf.decode_q6_k_block(q6_raw[start : start + 210])
                )
            np.testing.assert_array_equal(
                q6[row], np.asarray(expected, dtype=np.float32)
            )

        self.assertEqual(
            lfm2_reference_calibrate.encode_chat_prompt(model, "你好"),
            [1, 6, 6423, 708, 11754, 6400, 7, 708, 6, 64015, 708],
        )


if __name__ == "__main__":
    unittest.main()
