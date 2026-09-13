from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("analyze_qwen25_full_benchmark.py")
SPEC = importlib.util.spec_from_file_location("qwen25_full_benchmark", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def _log(*, bad_sum: bool = False) -> str:
    lines = []
    for turn in range(1, 4):
        lines.append(
            f"SOC_QWEN25_FULL_PHASE_END turn={turn} phase=prefill "
            "wall_cycles=310 program_cycles=300 programs=3 retained_context=3 kv_length=3"
        )
        lines.append(
            f"SOC_QWEN25_FULL_TOKEN_PERF turn={turn} index=0 "
            f"context_length={turn * 10} program_cycles=100"
        )
        lines.append(
            f"VERILATOR_SOC_QWEN25_FULL_TEXT_TOKEN turn={turn} index=0 "
            f"token_id=100 text_bytes=3 text_complete_cycle={turn * 1000 + 120} "
            "interval_cycles=120"
        )
        lines.append(
            f"SOC_QWEN25_FULL_TOKEN_PERF turn={turn} index=1 "
            f"context_length={turn * 10 + 1} program_cycles=200"
        )
        lines.append(
            f"VERILATOR_SOC_QWEN25_FULL_TEXT_TOKEN turn={turn} index=1 "
            f"token_id=101 text_bytes=2 text_complete_cycle={turn * 1000 + 340} "
            "interval_cycles=220"
        )
        lines.append(
            f"SOC_QWEN25_FULL_PHASE_END turn={turn} phase=decode "
            "wall_cycles=210 program_cycles=200 programs=1 retained_context=4 kv_length=4"
        )
        generation = 301 if bad_sum and turn == 2 else 300
        lines.append(
            f"SOC_QWEN25_FULL_TURN_END turn={turn} generated_tokens=2 "
            "tie_diverged=0 retained_context=4 kv_length=4 irq=4 programs=4 "
            f"first_token_cycles=100 decode_cycles=200 generation_cycles={generation}"
        )
    lines.extend(
        [
            "SOC_QWEN25_FULL_PASS generated_tokens=6 programs=12 tie_diverged=0 retained_context=12 kv_length=12",
            "VERILATOR_SOC_QWEN25_FULL_PASS sim_cycles=1600 host_wall_seconds=1.0",
        ]
    )
    return "\n".join(lines)


class Qwen25FullBenchmarkTests(unittest.TestCase):
    def test_reports_generation_decode_and_end_to_end_separately(self) -> None:
        report = BENCHMARK.analyze(_log(), clock_hz=1_000)
        aggregate = report["aggregate"]
        self.assertEqual(aggregate["generated_tokens"], 6)
        self.assertEqual(aggregate["generation_cycles"], 1020)
        self.assertAlmostEqual(aggregate["generation_token_per_s"], 5.8823529412)
        self.assertAlmostEqual(aggregate["steady_decode_token_per_s"], 4.5454545455)
        self.assertEqual(aggregate["npu_generation_cycles"], 900)
        self.assertAlmostEqual(
            aggregate["npu_program_generation_token_per_s"], 6.6666666667
        )
        self.assertAlmostEqual(
            aggregate["npu_program_token_per_s_including_prefill"], 4.0
        )

    def test_rejects_log_without_uart_text_completion(self) -> None:
        text = "\n".join(
            line for line in _log().splitlines()
            if not line.startswith("VERILATOR_SOC_QWEN25_FULL_TEXT_TOKEN ")
        )
        with self.assertRaisesRegex(
            BENCHMARK.BenchmarkError, "completed UART text-token"
        ):
            BENCHMARK.analyze(text)

    def test_rejects_staged_or_incomplete_log(self) -> None:
        with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "application pass"):
            BENCHMARK.analyze("SOC_QWEN25_STAGED_PASS\n")

    def test_rejects_inconsistent_cycle_accounting(self) -> None:
        with self.assertRaisesRegex(BENCHMARK.BenchmarkError, "cycle accounting"):
            BENCHMARK.analyze(_log(bad_sum=True))


if __name__ == "__main__":
    unittest.main()
