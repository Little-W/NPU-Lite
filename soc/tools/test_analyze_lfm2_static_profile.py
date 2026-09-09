#!/usr/bin/env python3
"""Unit tests for completed LFM2 static-decode SoC profile parsing."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "analyze_lfm2_static_profile", TOOLS / "analyze_lfm2_static_profile.py"
)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROFILE
SPEC.loader.exec_module(PROFILE)


def _completed_log(
    uart_line: str = "SOC_LFM2_STATIC_DECODE_PASS tokens=1 fixed_position=16",
    raw_token_id: int | None = 535,
) -> str:
    records = [
        "VERILATOR_SOC_LFM2_STATIC_STAGE_DONE "
        "stage=embedding kind=embedding completed=1 stage_command_count=1 "
        "stage_profile_started=1 stage_cycles=10 "
        "stage_dma_active=2 stage_any_engine_active=4 "
        "stage_axi_read_bytes=16 stage_matrix_pe_issue=0 "
        "stage_vector_pe_issue=0",
        "VERILATOR_SOC_LFM2_STATIC_STAGE_DONE "
        "stage=tail kind=argmax completed=3 stage_command_count=2 "
        "stage_profile_started=1 stage_cycles=20 "
        "stage_complex_active=5 stage_any_engine_active=6 "
        "stage_axi_read_bytes=8 stage_matrix_pe_issue=1 "
        "stage_vector_pe_issue=0",
    ]
    if raw_token_id is not None:
        records.append(f"SOC_LFM2_STATIC_DECODE_TOKEN last_token_id={raw_token_id}")
    records.extend(
        (
            uart_line,
            "VERILATOR_SOC_LFM2_STATIC_FULL_PASS cycles=1000 "
            "token_program_commands=3 accepted=3 submitted=3 completed=3 "
            "unmapped_ddr_read_bytes=0 unmapped_ddr_write_bytes=0 "
            "stage_profile_enabled=1 stage_profile_count=2 "
            "init_to_decode_launch_cycles=5 "
            "decode_launch_to_first_submit_cycles=2 "
            "decode_program_cycles=30 decode_done_to_uart_cycles=4 "
            "token_cycles=34 token_profile_started=1 token_command_completed=3 "
            "token_control_completed=1 token_dma_start=1 token_dma_task_done=1 "
            "token_matrix_start=1 token_matrix_task_done=1 "
            "token_npu_core_active=28 token_any_engine_active=22 "
            "token_dma_active=8 token_matrix_active=4 token_vector_active=0 "
            "token_complex_active=9 token_mif_active=7 "
            "token_axi_read_bytes=24 token_axi_write_bytes=0 "
            "token_cpu_minstret=12 token_matrix_pe_issue=1 "
            "token_vector_pe_issue=0 token_pe_idle=33 "
            "token_matrix_two_inflight=0 token_mif_r_beats=3 "
            "token_mif_r_gaps=2 token_mif_inter_request_idle=9",
            "",
        )
    )
    return "\n".join(records)


class AnalyzeLFM2StaticProfileTests(unittest.TestCase):
    def test_validates_and_renders_complete_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "full.log"
            log_path.write_text(_completed_log(), encoding="utf-8")
            profile = PROFILE.load_completed_profile(log_path)
            self.assertEqual(profile.raw_token_id, 535)
            self.assertEqual(profile.uart_line, "SOC_LFM2_STATIC_DECODE_PASS tokens=1 fixed_position=16")
            self.assertEqual([stage["stage"] for stage in profile.stages], ["embedding", "tail"])
            report = PROFILE.render_markdown(profile)
            self.assertIn("UART 原始 token ID：535", report)
            self.assertIn("Token 静态程序：3 条命令", report)
            self.assertIn("| embedding | embedding | 1 | 10 |", report)
            self.assertIn("| tail | argmax | 2 | 20 |", report)

    def test_command_line_checks_expected_raw_token(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "full.log"
            log_path.write_text(_completed_log(), encoding="utf-8")
            command = [
                sys.executable,
                str(TOOLS / "analyze_lfm2_static_profile.py"),
                str(log_path),
                "--expected-token",
                "535",
            ]
            good = subprocess.run(command, check=False, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            bad = subprocess.run(
                command[:-1] + ["534"], check=False, capture_output=True, text=True
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("does not match", bad.stdout)

    def test_rejects_missing_or_non_line_uart_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "bad.log"
            log_path.write_text(
                _completed_log("prefix SOC_LFM2_STATIC_DECODE_PASS tokens=1"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PROFILE.LFM2ProfileError, "UART"):
                PROFILE.load_completed_profile(log_path)

    def test_accepts_contiguous_uart_pass_before_terminal_record(self) -> None:
        """UART bytes may abut the harness terminal record without a newline."""

        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "contiguous.log"
            normal = _completed_log(raw_token_id=None)
            terminal = "VERILATOR_SOC_LFM2_STATIC_FULL_PASS"
            replacement = (
                "SOC_LFM2_STATIC_DECODE_PASS tokens=1"
                "SOC_LFM2_STATIC_DECODE_PASS tokens=1"
                + terminal
            )
            normal = normal.replace(
                "SOC_LFM2_STATIC_DECODE_PASS tokens=1 fixed_position=16\n"
                + terminal,
                replacement,
            )
            log_path.write_text(normal, encoding="utf-8")
            profile = PROFILE.load_completed_profile(log_path)
            self.assertEqual(profile.uart_line, "SOC_LFM2_STATIC_DECODE_PASS tokens=1")

    def test_rejects_unretired_engine_task(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "unretired.log"
            log_path.write_text(
                _completed_log().replace(
                    "token_dma_task_done=1", "token_dma_task_done=0"
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PROFILE.LFM2ProfileError, "start/done"):
                PROFILE.load_completed_profile(log_path)

    def test_rejects_log_with_prior_timeout_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log_path = Path(temporary) / "timed-out.log"
            log_path.write_text(
                "VERILATOR_SOC_LFM2_STATIC_SMOKE_TIMEOUT\n" + _completed_log(),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(PROFILE.LFM2ProfileError, "failure"):
                PROFILE.load_completed_profile(log_path)


if __name__ == "__main__":
    unittest.main()
