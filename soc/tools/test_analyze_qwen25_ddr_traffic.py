from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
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
            "ddr_read_bytes=800000 ddr_write_bytes=400000 mif_active=100000 "
            "mif_inter_request_idle=50000\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log") as handle:
            handle.write(text)
            handle.flush()
            report = ANALYZER.audit_log(Path(handle.name))
        self.assertEqual(report["program_cycles"], 200000)
        self.assertEqual(report["ddr_read_bytes"], 800000)
        self.assertEqual(report["bus_bits"], 64)
        self.assertAlmostEqual(report["clock_hz"], 100_000_000.0)
        self.assertAlmostEqual(report["token_per_second_at_100mhz"], 500.0)
        self.assertAlmostEqual(report["token_per_second_at_clock"], 500.0)
        self.assertAlmostEqual(report["whole_token_read_utilization"], 0.5)
        self.assertAlmostEqual(report["whole_token_write_utilization"], 0.25)
        self.assertAlmostEqual(report["whole_token_full_duplex_utilization"], 0.375)
        self.assertAlmostEqual(report["active_window_read_utilization"], 1.0)
        self.assertAlmostEqual(report["active_window_write_utilization"], 0.5)
        self.assertAlmostEqual(report["active_window_full_duplex_utilization"], 0.75)

    def test_custom_bus_bits_and_clock_hz(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=100 "
            "mif_r_beats=25 axi_write_beats=10 mif_active=50 "
            "mif_inter_request_idle=50\n"
            "VERILATOR_SOC_QWEN25_CHAT_PASS sim_cycles=200000 "
            "ddr_read_bytes=1600000 ddr_write_bytes=800000 mif_active=100000 "
            "mif_inter_request_idle=50000\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log") as handle:
            handle.write(text)
            handle.flush()
            report = ANALYZER.audit_log(
                Path(handle.name), bus_bits=128, clock_hz=200_000_000.0
            )
        self.assertEqual(report["bus_bits"], 128)
        self.assertAlmostEqual(report["clock_hz"], 200_000_000.0)
        # Backward-compatible 100 MHz key stays anchored to 100 MHz
        self.assertAlmostEqual(report["token_per_second_at_100mhz"], 500.0)
        self.assertAlmostEqual(report["token_per_second_at_clock"], 1000.0)
        # 128-bit bus = 16 bytes/beat -> 200000 * 16 = 3,200,000 bytes peak
        self.assertAlmostEqual(report["whole_token_read_utilization"], 0.5)
        self.assertAlmostEqual(report["whole_token_write_utilization"], 0.25)
        self.assertAlmostEqual(report["active_window_read_utilization"], 1.0)
        interval = report["latest_progress_interval"]
        self.assertEqual(interval["ddr_read_bytes"], 25 * 16)
        self.assertEqual(interval["ddr_write_bytes"], 10 * 16)

        with self.assertRaises(ValueError):
            ANALYZER.audit_log(Path(handle.name), bus_bits=12)
        with self.assertRaises(ValueError):
            ANALYZER.audit_log(Path(handle.name), clock_hz=0.0)

    def test_cli_accepts_bus_bits_and_clock_hz(self) -> None:
        doc = {"instructions": []}
        log_text = (
            "VERILATOR_SOC_QWEN25_CHAT_PASS sim_cycles=100000 "
            "ddr_read_bytes=1600000 ddr_write_bytes=0 mif_active=100000 "
            "mif_inter_request_idle=0\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / "doc.json"
            log_path = Path(tmpdir) / "sim.log"
            doc_path.write_text(json.dumps(doc), encoding="utf-8")
            log_path.write_text(log_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(MODULE_PATH),
                    str(doc_path),
                    "--soc-log",
                    str(log_path),
                    "--bus-bits",
                    "128",
                    "--clock-hz",
                    "250000000",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
        self.assertEqual(payload["soc"]["bus_bits"], 128)
        self.assertAlmostEqual(payload["soc"]["clock_hz"], 250_000_000.0)
        self.assertAlmostEqual(payload["soc"]["token_per_second_at_clock"], 2500.0)
        self.assertAlmostEqual(payload["soc"]["whole_token_read_utilization"], 1.0)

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

    def test_progress_interval_attributes_idle_and_utilization(self) -> None:
        fields = (
            "host_wall_seconds=1 accepted=4 dma_done=1 matrix_done=2 "
            "complex_done=1 dma_active=10 matrix_active=8 complex_active=12 "
            "mif_r_beats={beats} axi_read_beats={beats} "
            "axi_write_beats={write_beats} "
            "axi_read_write_overlap_cycles={overlap_beats} mif_active={active} "
            "mif_inter_request_idle={idle} mif_dma_valid_idle={dma_idle} "
            "mif_program_valid_idle={program_idle} "
            "mif_no_request_idle={none_idle} "
            "mif_no_req_mask0={mask0} mif_no_req_mask1={mask1} "
            "mif_no_req_mask2={mask2} mif_no_req_mask4={mask4} "
            "matrix_active_pe_slots={pe} matrix_available_pe_slots={slots} "
            "dma_matrix_overlap_cycles={overlap} "
            "matrix_compute_window_cycles={window}"
        )
        text = (
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=100 "
            + fields.format(
                beats=50, write_beats=20, overlap_beats=10,
                active=60, idle=40, dma_idle=8,
                program_idle=10, none_idle=22, pe=75, slots=100,
                mask0=10, mask1=5, mask2=4, mask4=3, overlap=5, window=30,
            )
            + "\nVERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=200 "
            + fields.format(
                beats=100, write_beats=40, overlap_beats=20,
                active=120, idle=80, dma_idle=18,
                program_idle=25, none_idle=37, pe=175, slots=200,
                mask0=18, mask1=8, mask2=7, mask4=4,
                overlap=15, window=60,
            )
            + "\n"
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log") as handle:
            handle.write(text)
            handle.flush()
            report = ANALYZER.audit_log(Path(handle.name))
        interval = report["latest_progress_interval"]
        self.assertEqual(interval["interval_cycles"], 100)
        self.assertEqual(interval["mif_dma_valid_idle_cycles"], 10)
        self.assertEqual(interval["mif_program_valid_idle_cycles"], 15)
        self.assertEqual(interval["mif_no_request_idle_cycles"], 15)
        self.assertEqual(
            interval["mif_no_request_engine_mask_cycles"],
            {0: 8, 1: 3, 2: 3, 3: 0, 4: 1, 5: 0, 6: 0, 7: 0},
        )
        self.assertEqual(interval["ddr_read_bytes"], 400)
        self.assertEqual(interval["ddr_write_bytes"], 160)
        self.assertEqual(interval["ddr_read_write_overlap_cycles"], 10)
        self.assertAlmostEqual(interval["ddr_read_bus_fraction_of_peak"], 0.5)
        self.assertAlmostEqual(interval["ddr_write_bus_fraction_of_peak"], 0.2)
        self.assertAlmostEqual(interval["ddr_full_duplex_fraction_of_peak"], 0.35)
        self.assertAlmostEqual(interval["ddr_read_write_overlap_fraction"], 0.1)
        self.assertAlmostEqual(interval["matrix_pe_utilization"], 1.0)

    def test_full_progress_interval_is_parsed(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_FULL_PROGRESS sim_cycles=100 "
            "axi_read_beats=40 axi_write_beats=4 mif_active=60 "
            "mif_inter_request_idle=35 mif_dma_valid_idle=5 "
            "mif_program_valid_idle=2 mif_no_request_idle=28 "
            "matrix_active_pe_slots=40 matrix_available_pe_slots=40 "
            "dma_matrix_overlap_cycles=30 matrix_compute_window_cycles=10\n"
            "VERILATOR_SOC_QWEN25_FULL_PROGRESS sim_cycles=200 "
            "axi_read_beats=80 axi_write_beats=8 mif_active=120 "
            "mif_inter_request_idle=70 mif_dma_valid_idle=10 "
            "mif_program_valid_idle=4 mif_no_request_idle=56 "
            "matrix_active_pe_slots=80 matrix_available_pe_slots=80 "
            "dma_matrix_overlap_cycles=60 matrix_compute_window_cycles=20\n"
        )
        interval = ANALYZER._progress_interval_diagnostics(text)
        self.assertEqual(interval["interval_cycles"], 100)
        self.assertEqual(interval["ddr_read_beats"], 40)
        self.assertEqual(interval["ddr_write_beats"], 4)
        self.assertEqual(interval["mif_no_request_idle_cycles"], 28)
        self.assertEqual(interval["matrix_pe_active_slots"], 40)
        self.assertAlmostEqual(interval["matrix_pe_utilization"], 1.0)

    def test_mirrored_progress_line_does_not_create_zero_interval(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=100 mif_active=20\n"
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=200 mif_active=40\n"
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=200 mif_active=40\n"
        )
        rows = ANALYZER._progress_rows(text)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["sim_cycles"], 200)
        interval = ANALYZER._progress_interval_diagnostics(text)
        self.assertEqual(interval["interval_cycles"], 100)
        self.assertEqual(interval["mif_active_cycles"], 20)

    def test_first_progress_snapshot_reports_cumulative_window(self) -> None:
        text = (
            "VERILATOR_SOC_QWEN25_CHAT_PROGRESS sim_cycles=1000 "
            "mif_r_beats=250 mif_active=300 mif_inter_request_idle=700 "
            "mif_dma_valid_idle=5 mif_program_valid_idle=3 "
            "mif_no_request_idle=692 matrix_active_pe_slots=40 "
            "matrix_available_pe_slots=50\n"
        )
        interval = ANALYZER._progress_interval_diagnostics(text)
        self.assertEqual(interval["from_sim_cycles"], 0)
        self.assertEqual(interval["interval_cycles"], 1000)
        self.assertAlmostEqual(interval["ddr_read_bus_fraction_of_peak"], 0.25)
        self.assertAlmostEqual(interval["matrix_pe_utilization"], 0.8)


if __name__ == "__main__":
    unittest.main()
