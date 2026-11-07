"""Persistent conversations must compare later turns, not only a first token."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from compiler.examples.qwen3_int8.qwen25_backend_parity import conversation_input


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "compiler/examples/qwen3_int8/qwen25_backend_parity.py"


class BackendParityTests(unittest.TestCase):
    def test_persistent_input_cannot_silently_clear_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "turns.txt"
            for text in ("你好\n/clear\n还记得吗\n", "你好\n/exit\n第二轮\n", "/exit\n"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    conversation_input("你好", path)

    def test_cli_compares_second_turn_and_never_claims_language_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            chat = work / "chat"
            chat.write_text("#!" + sys.executable + "\n" + '''
import os, sys
backend = sys.argv[sys.argv.index("--backend") + 1]
print("RTL Complex descriptor numerics", flush=True)
for turn, text in enumerate(line.strip() for line in sys.stdin if line.strip() != "/exit"):
    mismatch = os.environ.get("PARITY_TEST_MISMATCH") and backend == "cmodel" and turn == 1
    marker = "wrong" if mismatch else "same"
    print(f"QWEN_CPU_DIAGNOSTIC_HASH turn={turn} value={marker}", file=sys.stderr)
    print(f"QWEN_CHAT_LOGITS_TOPK turn={turn} value={marker}", file=sys.stderr)
    print(f"QWEN_CHAT_TOKEN_METRIC turn={turn} value={marker} wall_seconds=0.1", file=sys.stderr)
''', encoding="utf-8")
            chat.chmod(0o755)
            package = work / "test.npu"
            package.write_bytes(b"test package identity only")
            turns = work / "turns.txt"
            turns.write_text("请记住314159\n刚才的数字是什么\n/exit\n", encoding="utf-8")
            for mismatch in (False, True):
                output = work / str(mismatch)
                environment = dict(os.environ)
                for key in ("QWEN_CHAT_TEACHER_FORCE_IDS", "QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS", "QWEN_ALLOW_LEGACY_NUMERICS"):
                    environment.pop(key, None)
                if mismatch:
                    environment["PARITY_TEST_MISMATCH"] = "1"
                else:
                    environment.pop("PARITY_TEST_MISMATCH", None)
                result = subprocess.run([
                    sys.executable, str(RUNNER), "--chat", str(chat),
                    "--package", str(package), "--output-dir", str(output),
                    "--conversation-file", str(turns), "--max-new-tokens", "2",
                    "--max-context-tokens", "32768",
                ], env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, int(mismatch), result.stderr)
                report = json.loads((output / "parity.json").read_text())
                self.assertEqual(report["requested_turns"], 2)
                self.assertEqual(report["semantic_acceptance"], "not_evaluated")
                self.assertEqual(report["numerical_consistency_passed"], not mismatch)
                for item in report["comparisons"].values():
                    self.assertEqual(item["cpu_records"], 2)
                    self.assertEqual(item["cmodel_records"], 2)
                    if mismatch:
                        self.assertEqual(item["first_mismatches"][0][0], 1)


if __name__ == "__main__":
    unittest.main()
