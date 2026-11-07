"""An optional W8 head must remain expressible by existing affine W4 terms."""
import unittest
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'compiler/traditional'), str(ROOT / 'compiler/examples/qwen3_int8')]
from compiler.examples.qwen3_int8.export_awq_cpu_package import _w8_head_as_w4_pair, QwenInt8Error


class PairedHeadPrecisionTests(unittest.TestCase):
    def test_negative_codes_and_two_terms_match_direct_int8_math(self):
        codes = np.resize(np.arange(-127, 128), (4, 256)).astype(np.float32)
        codes[:, 0] = -127
        codes[:, 128] = 127
        dense = codes / np.float32(128)
        pair = _w8_head_as_w4_pair(dense, 128)
        self.assertEqual(pair.codes.shape, (512, 4))
        restored = ((pair.codes.astype(np.int16) - np.repeat(pair.zero_points, 128, axis=0))
                    * np.repeat(pair.scales, 128, axis=0))
        np.testing.assert_array_equal(restored[:256] + restored[256:], dense.T)
        np.testing.assert_array_equal(pair.signed_zero_points[:2], np.full((2, 4), -8))
        np.testing.assert_array_equal(pair.signed_zero_points[2:], np.zeros((2, 4)))
        x = np.arange(-128, 128, dtype=np.int32)
        # Independent integer dot: the two K halves merge before rounding.
        integer_pair = pair.signed_codes.astype(np.int64) - np.repeat(pair.signed_zero_points, 128, axis=0)
        combined = x @ integer_pair[:256] + 16 * (x @ integer_pair[256:])
        np.testing.assert_array_equal(combined, x @ codes.T.astype(np.int64))

    def test_unaligned_or_nonfinite_head_is_rejected(self):
        for value, group in ((np.zeros((2, 127)), 128), (np.zeros((2, 128)), 64), (np.full((2, 128), np.nan), 128)):
            with self.assertRaises(QwenInt8Error):
                _w8_head_as_w4_pair(value, group)


if __name__ == '__main__':
    unittest.main()
