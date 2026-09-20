from __future__ import annotations

import math
import struct
import unittest

from compiler.tvm_backend import qwen25_kv4_abi as kv4


class Qwen25Kv4AbiTests(unittest.TestCase):
    def _heads(self, phase: float) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(math.sin(phase + head * 0.23 + index * 0.17) * (0.15 + head)
                  for index in range(kv4.HEAD_DIM))
            for head in range(kv4.KV_HEADS)
        )

    def test_record_is_136_bytes_and_has_stable_offsets(self) -> None:
        offsets = kv4.record_offsets()
        self.assertEqual(kv4.KV4_RECORD_BYTES, 136)
        self.assertEqual(kv4.KV4_RECORD_BYTES % 8, 0)
        self.assertEqual(offsets, {
            "k_codes": 0, "v_codes": 64, "k_scales": 128,
            "v_scales": 132, "record_bytes": 136,
        })

    def test_round_trip_uses_stored_fp16_scale(self) -> None:
        k = self._heads(0.0)
        v = self._heads(0.8)
        record = kv4.pack_record(k, v)
        decoded_k, decoded_v = kv4.unpack_record(record)
        self.assertEqual(len(record), 136)
        for original_heads, decoded_heads in ((k, decoded_k), (v, decoded_v)):
            for original, decoded in zip(original_heads, decoded_heads):
                max_abs = max(abs(value) for value in original)
                self.assertLessEqual(
                    max(abs(left - right) for left, right in zip(original, decoded)),
                    max_abs / 6.0 + 1e-5,
                )
        # The scale fields are binary16, exactly what a DMA-gathered scale
        # stream exposes to a Direct W4A8/Complex consumer.
        self.assertGreater(struct.unpack_from("<e", record, 128)[0], 0.0)
        self.assertGreater(struct.unpack_from("<e", record, 134)[0], 0.0)

    def test_signed_nibble_layout_and_zero_head(self) -> None:
        codes, scale = kv4.quantize_head([0.0] * 62 + [-1.0, 1.0])
        self.assertEqual(scale, struct.unpack("<e", struct.pack("<e", 1.0 / 7.0))[0])
        self.assertEqual(codes[-1], 0x79)  # low=-7, high=+7
        zero_codes, zero_scale = kv4.quantize_head([0.0] * 64)
        self.assertEqual(zero_codes, bytes(32))
        self.assertEqual(zero_scale, 1.0)

    def test_rejects_invalid_shape_and_nonfinite_values(self) -> None:
        with self.assertRaises(kv4.Kv4AbiError):
            kv4.pack_record([tuple([0.0] * 64)], self._heads(0.0))
        with self.assertRaises(kv4.Kv4AbiError):
            kv4.quantize_head([float("nan")] * 64)
        with self.assertRaises(kv4.Kv4AbiError):
            kv4.unpack_record(bytes(135))


if __name__ == "__main__":
    unittest.main()


class Qwen25Kv4AttentionContractTests(unittest.TestCase):
    def test_qk_applies_each_k_head_scale_after_integer_dot(self) -> None:
        q = tuple((index % 11) - 5 for index in range(kv4.HEAD_DIM))
        k = tuple(math.cos(index * 0.13) * 0.4 for index in range(kv4.HEAD_DIM))
        packed, k_scale = kv4.quantize_head(k, role="K")
        q_scale = 0.03125
        actual = kv4.qk_score_from_w4a8(q, q_scale, packed, k_scale)
        reference = sum(
            int(code) * q_scale * value
            for code, value in zip(q, kv4.dequantize_head(packed, k_scale))
        )
        self.assertAlmostEqual(actual, reference, places=7)

    def test_pv_prescales_each_history_value_before_dynamic_a8(self) -> None:
        probabilities = (0.52, 0.21, 0.17, 0.10)
        v_scales = (0.125, 0.75, 0.03125, 0.5)
        codes, a_scale = kv4.pv_dynamic_a8_input(probabilities, v_scales)
        reconstructed = tuple(code * a_scale for code in codes)
        expected = tuple(p * scale for p, scale in zip(probabilities, v_scales))
        self.assertLess(max(abs(left - right) for left, right in zip(reconstructed, expected)), 0.001)
        # A post-dot scale is not equivalent once V scales vary by history
        # element.  Make that non-commutativity explicit in the ABI regression.
        v_codes = (3, -2, 5, 1)
        correct = sum(value * weight for value, weight in zip(v_codes, expected))
        wrong = sum(value * probability for value, probability in zip(v_codes, probabilities)) * v_scales[0]
        self.assertNotAlmostEqual(correct, wrong, places=4)

    def test_pv_rejects_invalid_scale_vector(self) -> None:
        with self.assertRaises(kv4.Kv4AbiError):
            kv4.pv_dynamic_a8_input((0.5,), (0.0,))
