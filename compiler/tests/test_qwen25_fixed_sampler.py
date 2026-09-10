from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class Qwen25FixedSamplerTests(unittest.TestCase):
    def test_integer_official_sampler_is_deterministic_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen25_fixed_sampler"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(ROOT / "soc/sw/apps/qwen25_static_full"),
                    str(ROOT / "soc/sw/apps/qwen25_static_full/qwen25_fixed_sampler.c"),
                    str(ROOT / "compiler/tests/qwen25_fixed_sampler_runner.c"),
                    "-o",
                    str(executable),
                ],
                check=True,
            )
            result = subprocess.run(
                [str(executable)], check=True, capture_output=True, text=True
            )
            self.assertIn("QWEN25_FIXED_SAMPLER_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
