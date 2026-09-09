from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend.llm_native_frontend import build_decode_ir, load_qwen_spec


class LlmNativeFrontendTests(unittest.TestCase):
    def test_qwen25_has_no_numeric_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 896,
                "intermediate_size": 4864, "num_hidden_layers": 24,
                "num_attention_heads": 14, "num_key_value_heads": 2,
                "vocab_size": 151936,
            }), encoding="utf-8")
            schedule = build_decode_ir(load_qwen_spec(config), max_context=64)
        self.assertEqual(schedule["host_numeric_operations"], 0)
        self.assertEqual(schedule["runtime_inputs"], ["token_id", "position", "valid_context"])
        self.assertEqual(sum(op["macro"] == "GROUPED_LINEAR" for op in schedule["operations"]), 24 * 7 + 1)
        self.assertFalse(any(op["engine"] == "host" for op in schedule["operations"]))

