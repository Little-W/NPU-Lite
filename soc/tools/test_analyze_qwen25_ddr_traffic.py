from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("analyze_qwen25_ddr_traffic.py")
SPEC = importlib.util.spec_from_file_location("qwen25_ddr_traffic", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)


class Qwen25DdrTrafficTests(unittest.TestCase):
    def test_interactive_chat_pass_is_measured(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_CHAT_PASS sim_cycles=200000 "
            "ddr_read_bytes=800000 mif_active=100000 "
            "mif_inter_request_idle=50000\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log") as handle:
            handle.write(text)
            handle.flush()
            report = ANALYZER.audit_log(Path(handle.name))
        self.assertEqual(report["program_cycles"], 200000)
        self.assertEqual(report["ddr_read_bytes"], 800000)
        self.assertAlmostEqual(report["token_per_second_at_100mhz"], 500.0)
        self.assertAlmostEqual(report["whole_token_read_utilization"], 0.5)
        self.assertAlmostEqual(report["active_window_read_utilization"], 1.0)

    def test_full_benchmark_marker_remains_supported(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_FULL_PHASE_COUNTERS "
            "program_cycles=100\n"
            "SOC_QWEN25_FULL_PASS ddr_read_bytes=80 mif_active=10 "
            "mif_inter_request_idle=5\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log") as handle:
            handle.write(text)
            handle.flush()
            report = ANALYZER.audit_log(Path(handle.name))
        self.assertEqual(report["program_cycles"], 100)
        self.assertEqual(report["ddr_read_bytes"], 80)


if __name__ == "__main__":
    unittest.main()
