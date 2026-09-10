from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLE = REPOSITORY / "compiler" / "examples" / "qwen3_int8"
FRONTEND = EXAMPLE / "chat.cpp"
FAKE_RUNTIME = Path(__file__).with_name("qwen3_chat_fake_runtime.cpp")
GENERATION_CONTROL_RUNNER = Path(__file__).with_name(
    "qwen3_generation_control_runner.cpp"
)


@unittest.skipIf(shutil.which("c++") is None, "a C++17 compiler is required")
class Qwen3ChatFrontendTests(unittest.TestCase):
    def test_disabled_thinking_stops_before_stray_think_markup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_generation_control"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-I{EXAMPLE}",
                    str(GENERATION_CONTROL_RUNNER),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result = subprocess.run(
                [str(executable)],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_terminal_frontend_streams_utf8_and_clears_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-I{EXAMPLE}",
                    str(FRONTEND),
                    str(FAKE_RUNTIME),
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
                    "--package",
                    "unused-in-native-test.npu",
                    "--backend",
                    "cpu",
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
        self.assertIn("Qwen3 INT8 终端对话已就绪（native-test，纯 C++ Runtime）", result.stdout)
        self.assertNotIn("正在计算首个 token", result.stdout)
        self.assertEqual(result.stdout.count("Qwen> 回声：你好"), 1)
        self.assertIn("聊天历史已清除。", result.stdout)
        self.assertEqual(result.stdout.count("Qwen> 回声：再见"), 1)

    def test_help_does_not_start_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    f"-I{EXAMPLE}",
                    str(FRONTEND),
                    str(FAKE_RUNTIME),
                    "-o",
                    str(executable),
                ],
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
        self.assertIn("--backend cmodel|cpu|rtl_sim", result.stdout)
        self.assertNotIn("--python", result.stdout)
        self.assertNotIn("--worker", result.stdout)

    def test_terminal_frontend_reuses_runtime_across_turns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-I{EXAMPLE}",
                    str(FRONTEND),
                    str(FAKE_RUNTIME),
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
                    "--package",
                    "unused-in-native-test.npu",
                    "--backend",
                    "cpu",
                ],
                input="你好\n说话不准带表情\n/exit\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Qwen> 回声：你好", result.stdout)
        self.assertIn("Qwen> 续聊：你好 -> 说话不准带表情", result.stdout)

    def test_terminal_frontend_accepts_standard_sampling_controls(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat"
            subprocess.run(
                [
                    "c++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    "-Werror", "-Wpedantic", f"-I{EXAMPLE}", str(FRONTEND),
                    str(FAKE_RUNTIME), "-o", str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result = subprocess.run(
                [
                    str(executable), "--package", "unused.npu", "--backend", "cpu",
                    "--do-sample", "--temperature", "0.7", "--top-p", "0.8",
                    "--top-k", "20", "--repetition-penalty", "1.1", "--seed", "42",
                ],
                input="你好\n/exit\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Qwen> 回声：你好", result.stdout)

    def test_rtl_sim_prints_cycle_and_scaled_cpu_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "qwen3_chat"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-I{EXAMPLE}",
                    str(FRONTEND),
                    str(FAKE_RUNTIME),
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
                    "--package",
                    "unused-in-native-test.npu",
                    "--backend",
                    "rtl_sim",
                ],
                input="你好\n/exit\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[rtl_sim] NPU: 1000 cycles, 100 MHz", result.stdout)
        self.assertIn("CPU: host 0.002000 s x 500 = 1.000000 s", result.stdout)

    def test_frontend_has_no_process_or_python_bridge(self) -> None:
        source = FRONTEND.read_text(encoding="utf-8")
        for forbidden in ("fork(", "execv", "python", "chat_worker", "popen("):
            self.assertNotIn(forbidden, source.lower())


if __name__ == "__main__":
    unittest.main()
