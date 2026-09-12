from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
FRONTEND = (
    REPOSITORY
    / "compiler"
    / "examples"
    / "qwen3_int8"
    / "chat_python_frontend.cpp"
)
FAKE_WORKER = Path(__file__).with_name("qwen3_chat_python_fake_worker.py")


@unittest.skipIf(shutil.which("c++") is None, "a C++17 compiler is required")
class Qwen3ChatPythonFrontendTests(unittest.TestCase):
    def test_terminal_frontend_streams_utf8_and_clears_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat_python"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    str(FRONTEND),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result = subprocess.run(
                [
                    str(executable),
                    "--python",
                    sys.executable,
                    "--worker",
                    str(FAKE_WORKER),
                    "--max-new-tokens",
                    "512",
                ],
                input="你好\n/clear\n再见\n/exit\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Qwen3 Python 参考对话已就绪（CUDA）", result.stdout)
        self.assertIn("Qwen> 回声：你好", result.stdout)
        self.assertIn("聊天历史已清除。", result.stdout)
        self.assertIn("Qwen> 回声：再见", result.stdout)

    def test_help_does_not_start_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat_python"
            subprocess.run(
                ["c++", "-std=c++17", str(FRONTEND), "-o", str(executable)],
                check=True,
            )
            result = subprocess.run(
                [str(executable), "--help"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--backend", result.stdout)
        self.assertIn("--enable-thinking", result.stdout)

    def test_backend_override_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat_python"
            subprocess.run(
                ["c++", "-std=c++17", str(FRONTEND), "-o", str(executable)],
                check=True,
            )
            result = subprocess.run(
                [str(executable), "--backend", "cmodel"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown option: --backend", result.stderr)

    def test_cpu_device_is_forwarded_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat_python"
            subprocess.run(
                ["c++", "-std=c++17", str(FRONTEND), "-o", str(executable)],
                check=True,
            )
            result = subprocess.run(
                [
                    str(executable), "--python", sys.executable,
                    "--worker", str(FAKE_WORKER), "--device", "cpu",
                ],
                input="/exit\n", capture_output=True, text=True, timeout=10,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Python 参考对话已就绪（CPU）", result.stdout)


if __name__ == "__main__":
    unittest.main()
