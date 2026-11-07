"""A vocabulary-wide INT8 scale must not be mandatory for embedding lookup."""
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler/traditional"))
sys.path.insert(0, str(ROOT / "compiler/examples/qwen3_int8"))

from compiler.examples.qwen3_int8 import export_awq_cpu_package as exporter


class EmbeddingPrecisionTests(unittest.TestCase):
    def test_fp16_preserves_native_bits_including_small_rows(self):
        native = np.asarray([
            [0.0, -0.0, 1.0e-5, -1.0e-5],
            [0.125, -0.25, 0.5, 8.0],
        ], dtype="<f2")
        kind, payload = exporter._embedding_payload(native, "float16", 8.0 / 127.0)
        self.assertEqual(kind, exporter.TENSOR_FLOAT16)
        self.assertEqual(payload, native.tobytes())
        _, legacy = exporter._embedding_payload(native, "int8", 8.0 / 127.0)
        codes = np.frombuffer(legacy, dtype=np.int8).reshape(native.shape)
        self.assertEqual(codes[0].tolist(), [0, 0, 0, 0])
        recovered = np.frombuffer(payload, dtype="<f2").reshape(native.shape)
        self.assertNotEqual(float(recovered[0, 2]), 0.0)

    def test_explicit_int8_keeps_legacy_export_bytes(self):
        for dtype in (np.float16, np.float32):
            values = np.asarray([[0, 0.5, 1.5, 127.5, -128.5, 200]], dtype=dtype)
            values = values[:, ::-1]
            kind, payload = exporter._embedding_payload(values, "int8", 1.0)
            expected = np.clip(np.rint(values / 1.0), -128, 127).astype(np.int8)
            self.assertEqual(kind, exporter.TENSOR_INT8)
            self.assertEqual(payload, expected.tobytes())

    def test_invalid_lookup_table_or_int8_scale_is_rejected(self):
        for value in (np.zeros(3), np.asarray([[float("nan")]])):
            with self.assertRaises(exporter.QwenInt8Error):
                exporter._embedding_payload(value, "float16", 1.0)
        for scale in (0, -1, float("inf")):
            with self.assertRaises(exporter.QwenInt8Error):
                exporter._embedding_payload(np.zeros((2, 3)), "int8", scale)


if __name__ == "__main__":
    unittest.main()
