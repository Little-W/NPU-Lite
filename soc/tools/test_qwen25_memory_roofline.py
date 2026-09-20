from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("qwen25_memory_roofline.py")
SPEC = importlib.util.spec_from_file_location("qwen25_memory_roofline", PATH)
assert SPEC is not None and SPEC.loader is not None
ROOFLINE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ROOFLINE
SPEC.loader.exec_module(ROOFLINE)


class Qwen25MemoryRooflineTests(unittest.TestCase):
    def test_current_int16_kv_cannot_reach_19_token_per_second(self) -> None:
        result = ROOFLINE.estimate(
            context_tokens=32_768, kv_bits=16, kv_scale_bytes=0,
            target_tokens_per_second=1.9, clock_hz=100_000_000,
            data_bus_bits=64, efficiency=0.90,
        )
        self.assertEqual(result.kv_record_bytes, 512)
        self.assertEqual(result.kv_history_bytes, 402_653_184)
        self.assertLess(result.ceiling_tokens_per_second, 1.1)
        self.assertGreater(result.required_efficiency, 1.0)

    def test_int8_kv_is_still_below_target_at_90_percent(self) -> None:
        result = ROOFLINE.estimate(
            context_tokens=32_768, kv_bits=8, kv_scale_bytes=2,
            target_tokens_per_second=1.9, clock_hz=100_000_000,
            data_bus_bits=64, efficiency=0.90,
        )
        self.assertEqual(result.kv_record_bytes, 264)
        self.assertLess(result.ceiling_tokens_per_second, 1.9)
        self.assertGreater(result.required_efficiency, 0.90)

    def test_kv4_with_head_scales_is_the_first_90_percent_candidate(self) -> None:
        result = ROOFLINE.estimate(
            context_tokens=32_768, kv_bits=4, kv_scale_bytes=2,
            target_tokens_per_second=1.9, clock_hz=100_000_000,
            data_bus_bits=64, efficiency=0.90,
        )
        self.assertEqual(result.kv_record_bytes, 136)
        self.assertGreater(result.ceiling_tokens_per_second, 1.9)
        self.assertLess(result.required_efficiency, 0.90)

    def test_rejects_non_byte_bus_and_unknown_kv_width(self) -> None:
        with self.assertRaises(ValueError):
            ROOFLINE.estimate(
                context_tokens=1, kv_bits=3, kv_scale_bytes=0,
                target_tokens_per_second=1, clock_hz=1, data_bus_bits=8,
                efficiency=1,
            )
        with self.assertRaises(ValueError):
            ROOFLINE.estimate(
                context_tokens=1, kv_bits=4, kv_scale_bytes=0,
                target_tokens_per_second=1, clock_hz=1, data_bus_bits=7,
                efficiency=1,
            )


if __name__ == "__main__":
    unittest.main()
