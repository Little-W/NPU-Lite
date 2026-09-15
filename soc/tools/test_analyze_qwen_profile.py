#!/usr/bin/env python3
"""Regression tests for Qwen and Qwen2.5 SoC profile analysis."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "analyze_qwen_profile", TOOLS / "analyze_qwen_profile.py"
)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROFILE
SPEC.loader.exec_module(PROFILE)


# Exact 1,000,000-cycle sample from the 2026-09-10 Qwen2.5 staged 8-PE
# telemetry run.  It protects the distinction between physical PE slot
# utilization and the expected 50% logical-step/two-phase ratio.
BASELINE_8PE_PROGRESS = (
    "VERILATOR_SOC_QWEN25_STAGED_PROGRESS "
    "sim_cycles=1000000 host_wall_seconds=17.243 accepted=2140 dma_done=1425 "
    "matrix_done=707 complex_done=0 dma_active=905991 matrix_active=719491 "
    "complex_active=0 npu_any_active=962789 npu_session_active=983399 "
    "axi_read_requests=4409 axi_read_beats=759299 dma_l1_stalls=48 "
    "matrix_l1_stalls=0 pe_issues=79248 matrix_compute_window_cycles=22624 "
    "matrix_active_step_cycles=11312 matrix_active_pe_slots=180992 "
    "matrix_available_pe_slots=180992 dma_matrix_overlap_cycles=662693 "
    "cpu_instructions=715902"
)
BASELINE_8PE_TOKEN = (
    "SOC_QWEN25_STAGED_TOKEN token_id=108386 expected=108386 cycles=49702529"
)
BASELINE_8PE_PASS = (
    "VERILATOR_SOC_QWEN25_STAGED_PASS sim_cycles=49714587 "
    "accepted=84991 dma_done=51861 matrix_done=32536 complex_done=594 "
    "dma_active=41325395 matrix_active=35061352 npu_any_active=48247458 "
    "npu_session_active=49280339 matrix_compute_window_cycles=1041152 "
    "matrix_active_step_cycles=520576 matrix_active_pe_slots=8329216 "
    "matrix_available_pe_slots=8329216 dma_matrix_overlap_cycles=28957137"
)


def _composition(n: int = 896) -> dict[str, object]:
    return {
        "format": "transformer_npu.qwen25_awq_w4a8_composition.v1",
        "coverage": {"matrix_command_count": 63},
        "linears": [
            {
                "k": 896,
                "n": n,
                "group_size": 128,
                "group_count": 7,
                "tile_count": (n + 15) // 16,
                "segments": [0],
            },
            {
                "k": 4864,
                "n": 4864,
                "group_size": 128,
                "group_count": 38,
                "tile_count": 304,
                "segments": [1],
            },
        ],
        "segments": [
            {"linear_index": 0, "columns": [0, n]},
            {"linear_index": 1, "columns": [0, 4864]},
        ],
    }


class AnalyzeQwenProfileTests(unittest.TestCase):
    def test_staged_progress_reports_exact_8pe_utilization(self) -> None:
        record = PROFILE.parse_progress_record(BASELINE_8PE_PROGRESS)
        utilization = PROFILE.matrix_utilization(record)
        self.assertIsNotNone(utilization)
        assert utilization is not None
        self.assertEqual(utilization.physical_pe_count, 8)
        self.assertEqual(utilization.physical_slot_utilization, 1.0)
        self.assertEqual(utilization.logical_step_to_compute_window, 0.5)
        self.assertEqual(utilization.pe_idle_slots, 0)
        self.assertEqual(utilization.pe_idle_window_cycles, 696867)
        self.assertAlmostEqual(
            utilization.global_physical_slot_utilization,
            180992 / (1000000 * 8),
        )
        self.assertAlmostEqual(
            utilization.matrix_active_to_total, 719491 / 1000000
        )
        self.assertAlmostEqual(
            utilization.dma_overlap_to_matrix_active, 662693 / 719491
        )

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            PROFILE.report_progress([record])
        rendered = output.getvalue()
        self.assertIn(
            "physical_pe_slot_utilization 180992/180992 100.00%", rendered
        )
        self.assertIn(
            "logical_step_to_compute_window_two_phase_ratio "
            "11312/22624 50.00%", rendered
        )
        self.assertIn("not bubble rate", rendered)
        self.assertIn("pe_idle_window_cycles 696867 96.86%", rendered)

    def test_progress_reports_independent_full_duplex_axi_utilization(self) -> None:
        record = PROFILE.parse_progress_record(
            BASELINE_8PE_PROGRESS
            + " axi_write_requests=125 axi_write_beats=500000"
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            PROFILE.report_progress([record])
        rendered = output.getvalue()
        self.assertIn(
            "npu_axi_read_beat_utilization 759299 75.93%", rendered
        )
        self.assertIn(
            "npu_axi_write_beat_utilization 500000 50.00%", rendered
        )
        self.assertIn(
            "npu_axi_full_duplex_beat_utilization 1259299 62.96%", rendered
        )

    def test_staged_pass_is_a_supported_final_snapshot(self) -> None:
        record = PROFILE.parse_progress_record(BASELINE_8PE_PASS)
        record["token_cycles"] = PROFILE.parse_staged_token_cycles(
            BASELINE_8PE_TOKEN
        )
        utilization = PROFILE.matrix_utilization(record)
        self.assertIsNotNone(utilization)
        assert utilization is not None
        self.assertEqual(utilization.physical_pe_count, 8)
        self.assertEqual(utilization.physical_slot_utilization, 1.0)
        self.assertEqual(utilization.logical_step_to_compute_window, 0.5)
        self.assertEqual(utilization.pe_idle_window_cycles, 34020200)
        self.assertAlmostEqual(
            100.0 * utilization.global_physical_slot_utilization,
            2.094766646582511,
        )
        self.assertEqual(utilization.global_pe_idle_slots, 389291016)

    def test_command_line_can_gate_8pe_and_full_slot_occupancy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "qwen25-staged.log"
            composition_path = Path(temporary) / "composition.json"
            log_path.write_text(
                "\n".join(
                    (BASELINE_8PE_PROGRESS, BASELINE_8PE_TOKEN, BASELINE_8PE_PASS)
                ) + "\n",
                encoding="utf-8",
            )
            composition_path.write_text(
                json.dumps(_composition()), encoding="utf-8"
            )
            command = [
                sys.executable,
                str(TOOLS / "analyze_qwen_profile.py"),
                str(log_path),
                "--expected-physical-pes",
                "8",
                "--min-physical-slot-utilization",
                "100",
                "--min-global-pe-slot-utilization",
                "2.0948",
                "--composition",
                str(composition_path),
                "--min-effective-mac-utilization",
                "100",
            ]
            result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            wrong_pe_count = subprocess.run([
                sys.executable,
                str(TOOLS / "analyze_qwen_profile.py"),
                str(log_path),
                "--expected-physical-pes",
                "4",
            ], check=False, capture_output=True, text=True)
            self.assertEqual(wrong_pe_count.returncode, 2)
            self.assertIn("does not match expected 4", wrong_pe_count.stderr)

            below_global_command = list(command)
            below_global_command[
                below_global_command.index("--min-global-pe-slot-utilization") + 1
            ] = "2.0949"
            below_global_floor = subprocess.run(
                below_global_command,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(below_global_floor.returncode, 2)
            self.assertIn("global PE slot utilization", below_global_floor.stderr)

            composition_path.write_text(
                json.dumps(_composition(n=895)), encoding="utf-8"
            )
            padded = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            self.assertEqual(padded.returncode, 2)
            self.assertIn("non-padding effective MAC utilization", padded.stderr)

    def test_rejects_inconsistent_slot_counters(self) -> None:
        record = PROFILE.parse_progress_record(BASELINE_8PE_PROGRESS)
        record["matrix_active_pe_slots"] += 1
        with self.assertRaisesRegex(
            PROFILE.ProfileError, "active_pe_slots exceeds"
        ):
            PROFILE.matrix_utilization(record)

    def test_composition_proves_nonpadding_effective_mac_utilization(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "composition.json"
            path.write_text(json.dumps(_composition()), encoding="utf-8")
            utilization = PROFILE.load_composition_mac_utilization(path)
            self.assertEqual(utilization.linear_count, 2)
            self.assertEqual(utilization.aligned_linears, 2)
            self.assertEqual(utilization.aligned_segments, 2)
            self.assertEqual(utilization.efficiency, 1.0)
            self.assertEqual(utilization.k_values, (896, 4864))
            self.assertEqual(utilization.n_values, (896, 4864))

            path.write_text(json.dumps(_composition(n=895)), encoding="utf-8")
            tailed = PROFILE.load_composition_mac_utilization(path)
            self.assertLess(tailed.efficiency, 1.0)
            self.assertEqual(tailed.aligned_linears, 1)
            self.assertEqual(tailed.aligned_segments, 1)


if __name__ == "__main__":
    unittest.main()
