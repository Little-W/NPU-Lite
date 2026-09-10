from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import torch

from compiler.tvm_backend.qwen25_w4a8_calibration import (
    ActivationRangeRecorder,
    Qwen25CalibrationError,
    attach_calibration_hash,
    chat_template_token_ids,
    install_calibration_hooks,
    remove_calibration_hooks,
    render_calibration,
    symmetric_int8_scale,
    verify_calibration_hash,
    write_calibration,
)


class _TinyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)
        self.k_proj = torch.nn.Linear(4, 2)
        self.v_proj = torch.nn.Linear(4, 2)
        self.o_proj = torch.nn.Linear(4, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        query = self.q_proj(value)
        # Execute K/V even though this fixture only needs a shape-compatible
        # attention result to exercise all calibration hooks.
        context = self.k_proj(value).mean(dim=-1, keepdim=True)
        context = context + self.v_proj(value).mean(dim=-1, keepdim=True)
        return self.o_proj(query + context)


class _TinyMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 4)
        self.up_proj = torch.nn.Linear(4, 4)
        self.act_fn = torch.nn.SiLU()
        self.down_proj = torch.nn.Linear(4, 4)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(value)) * self.up_proj(value))


class _TinyDecoderLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(4)
        self.self_attn = _TinyAttention()
        self.post_attention_layernorm = torch.nn.LayerNorm(4)
        self.mlp = _TinyMLP()

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor]:
        value = value + self.self_attn(self.input_layernorm(value))
        value = value + self.mlp(self.post_attention_layernorm(value))
        return (value,)


class _TinyBackbone(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.layers = torch.nn.ModuleList([_TinyDecoderLayer()])
        self.norm = torch.nn.LayerNorm(4)


class _TinyQwen(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _TinyBackbone()
        self.lm_head = torch.nn.Linear(4, 8, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        value = self.model.embed_tokens(token_ids)
        for layer in self.model.layers:
            value = layer(value)[0]
        return self.lm_head(self.model.norm(value))


class Qwen25W4A8CalibrationTests(unittest.TestCase):
    def test_chat_template_result_is_flattened(self) -> None:
        self.assertEqual(chat_template_token_ids({"input_ids": [[1, 2, 3]]}), [1, 2, 3])
        with self.assertRaises(Qwen25CalibrationError):
            chat_template_token_ids({"attention_mask": [[1]]})

    def test_symmetric_scale_is_positive_finite_binary32(self) -> None:
        scale = symmetric_int8_scale(12.7, 1.05)
        self.assertEqual(scale, struct.unpack("<f", struct.pack("<f", scale))[0])
        self.assertAlmostEqual(scale, 0.105, places=7)
        self.assertEqual(symmetric_int8_scale(0.0), 2.0**-24)
        for maximum, headroom in (
            (-1.0, 1.0),
            (float("nan"), 1.0),
            (1.0, 0.99),
        ):
            with self.assertRaises(Qwen25CalibrationError):
                symmetric_int8_scale(maximum, headroom)

    def test_hooks_cover_every_linear_boundary_and_key_intermediate(self) -> None:
        torch.manual_seed(17)
        model = _TinyQwen().eval()
        recorder = ActivationRangeRecorder()
        handles, linears = install_calibration_hooks(model, recorder)
        try:
            with torch.inference_mode():
                output = model(torch.tensor([[1, 2, 3]], dtype=torch.long))
        finally:
            remove_calibration_hooks(handles)

        self.assertEqual(output.shape, (1, 3, 8))
        self.assertEqual(len(linears), 7)
        self.assertEqual(len(recorder.names), 25)
        for name in linears:
            self.assertIn(f"{name}.input", recorder.names)
            self.assertIn(f"{name}.output", recorder.names)
        self.assertTrue(
            {
                "model.embed_tokens.output",
                "model.layers.0.input",
                "model.layers.0.input_layernorm.output",
                "model.layers.0.self_attn.output",
                "model.layers.0.post_attention_layernorm.input",
                "model.layers.0.post_attention_layernorm.output",
                "model.layers.0.mlp.act_fn.output",
                "model.layers.0.mlp.output",
                "model.layers.0.output",
                "model.norm.output",
                "lm_head.output",
            }.issubset(recorder.names)
        )
        profiles = recorder.tensor_profiles()
        self.assertEqual(len(profiles), len(recorder.names))
        self.assertEqual([entry["name"] for entry in profiles], sorted(recorder.names))
        for entry in profiles:
            quantization = entry["quantization"]
            self.assertEqual(quantization["zero_point"], 0)
            self.assertGreater(quantization["scale"], 0.0)
            self.assertTrue(math.isfinite(quantization["scale"]))

    def test_nonfinite_hook_value_is_rejected(self) -> None:
        recorder = ActivationRangeRecorder()
        with self.assertRaisesRegex(Qwen25CalibrationError, "NaN or infinity"):
            recorder.observe("bad", "fixture", torch.tensor([float("inf")]))

    def test_prompt_calibration_includes_every_position(self) -> None:
        values = torch.tensor([[[-80.0, 1.0], [2.0, 3.0]]])
        full_prompt = ActivationRangeRecorder()
        full_prompt.observe("activation", "fixture", values)
        decode_only = ActivationRangeRecorder(decode_position_only=True)
        decode_only.observe("activation", "fixture", values)

        full_profile = full_prompt.tensor_profiles(headroom=1.0)[0]
        decode_profile = decode_only.tensor_profiles(headroom=1.0)[0]
        self.assertEqual(full_profile["absolute_maximum"], 80.0)
        self.assertEqual(decode_profile["absolute_maximum"], 3.0)
        self.assertGreater(
            full_profile["quantization"]["scale"],
            decode_profile["quantization"]["scale"],
        )

    def test_hash_and_json_are_canonical_and_atomically_written(self) -> None:
        document = attach_calibration_hash(
            {"format": "fixture", "prompt": "你好", "tensors": []}
        )
        self.assertTrue(verify_calibration_hash(document))
        self.assertEqual(render_calibration(document), render_calibration(document))
        decoded = json.loads(render_calibration(document))
        self.assertEqual(decoded, document)
        tampered = dict(document)
        tampered["prompt"] = "changed"
        self.assertFalse(verify_calibration_hash(tampered))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "nested" / "calibration.json"
            write_calibration(document, output)
            self.assertEqual(output.read_text(encoding="utf-8"), render_calibration(document))


if __name__ == "__main__":
    unittest.main()
