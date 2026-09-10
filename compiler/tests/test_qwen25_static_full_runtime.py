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
    def test_three_turn_session_preserves_history_and_reports_pe_slots(self) -> None:
        cc = shutil.which("cc")
        if cc is None:
            self.skipTest("C compiler unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "runner"
            subprocess.run(
                [
                    cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-Wpedantic", "-I", str(RUNTIME),
                    str(ROOT / "tests/qwen25_static_full_runtime_runner.c"),
                    str(RUNTIME / "qwen25_static_full_runtime.c"),
                    "-o", str(binary),
                ],
                check=True, capture_output=True, text=True,
            )
            completed = subprocess.run(
                [str(binary)], check=True, capture_output=True, text=True
            )
        self.assertIn("TURN turn=1 cycles=201 pe_slots=120/160 util_ppm=750000", completed.stdout)
        self.assertIn("TURN turn=2 cycles=102 pe_slots=60/80 util_ppm=750000", completed.stdout)
        self.assertIn("TURN turn=3 cycles=207 pe_slots=120/160 util_ppm=750000", completed.stdout)
        self.assertIn(
            "PASS position=5 retained_first=2 retained=3 next_slot=2 "
            "uart_tokens=3 pe_util_ppm=750000",
            completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
