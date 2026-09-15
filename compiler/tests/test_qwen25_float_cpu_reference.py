from __future__ import annotations

import unittest
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "examples" / "qwen3_int8"))

from compiler.examples.qwen3_int8 import (  # noqa: E402
    export_awq_float_cpu_package as exporter,
)


class Qwen25FloatCpuReferenceTests(unittest.TestCase):
    def test_package_marker_selects_awq_float_operator_path(self) -> None:
        self.assertEqual(exporter.AWQ_FLOAT_CPU_PACKAGE_MARKER, 1)

    def test_reference_keeps_distinct_weight_and_activation_types(self) -> None:
        self.assertEqual(exporter.TENSOR_DIRECT_INT4, 7)
        self.assertEqual(exporter.TENSOR_FLOAT16, 9)
        self.assertNotEqual(exporter.TENSOR_DIRECT_INT4, exporter.TENSOR_FLOAT16)


if __name__ == "__main__":
    unittest.main()
