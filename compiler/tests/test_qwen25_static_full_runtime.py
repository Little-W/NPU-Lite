"""Host test for persistent Qwen2.5 SoC session and KV-ring bookkeeping."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT.parent / "soc/sw/apps/qwen25_static_full"


class Qwen25StaticFullRuntimeTests(unittest.TestCase):
    def _compile_and_run(self, source: Path, temporary: str) -> str:
        cc = shutil.which("cc")
        if cc is None:
            self.skipTest("C compiler unavailable")
        binary = Path(temporary) / source.stem
        subprocess.run(
            [
                cc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                "-Wpedantic", "-I", str(RUNTIME), str(source),
                str(RUNTIME / "qwen25_static_full_runtime.c"), "-o", str(binary),
            ],
            check=True, capture_output=True, text=True,
        )
        completed = subprocess.run(
            [str(binary)], check=True, capture_output=True, text=True
        )
        return completed.stdout

    def test_three_turn_session_preserves_history_and_reports_pe_slots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = self._compile_and_run(
                ROOT / "tests/qwen25_static_full_runtime_runner.c", temporary
            )
        self.assertIn("TURN turn=1 cycles=201 pe_slots=120/160 util_ppm=750000", output)
        self.assertIn("TURN turn=2 cycles=102 pe_slots=60/80 util_ppm=750000", output)
        self.assertIn("TURN turn=3 cycles=207 pe_slots=120/160 util_ppm=750000", output)
        self.assertIn(
            "PASS position=5 retained_first=2 retained=3 next_slot=2 "
            "uart_tokens=3 pe_util_ppm=750000",
            output,
        )

    def test_reusable_q25ful2_command_graph_is_consumed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = self._compile_and_run(
                ROOT / "tests/qwen25_reusable_runtime_runner.c", temporary
            )
        self.assertIn(
            "PASS reusable launches=3 context_calls=3 position=3 slot=0", output
        )

    def test_prefill_prefix_updates_kv_without_reading_logits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = self._compile_and_run(ROOT / "tests/qwen25_prefill_runtime_runner.c", temporary)
        self.assertIn("PREFILL_RUNTIME_PASS", output)

    def test_program_completion_requires_idle_sticky_done_and_task_drain(self) -> None:
        cc = shutil.which("cc")
        if cc is None:
            self.skipTest("C compiler unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "completion"
            subprocess.run([
                cc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                "-I", str(ROOT.parent / "driver/include"),
                "-I", str(ROOT.parent / "soc/sw/platform"),
                str(ROOT / "tests/npu_soc_program_completion_runner.c"),
                "-o", str(binary),
            ], check=True, capture_output=True, text=True)
            result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
        self.assertIn("SOC_PROGRAM_TERMINAL_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
