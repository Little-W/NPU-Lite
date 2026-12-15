from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required")
import torch

from compiler.tvm_backend.qwen25_w4a8_calibration import (
    ATTENTION_FORMAT,
    ATTENTION_FORMAT_VERSION,
    CALIBRATION_CORPUS_FORMAT,
    ActivationRangeRecorder,
    AttentionRangeRecorder,
    Qwen25CalibrationError,
    attach_calibration_hash,
    attention_static_scales,
    chat_template_token_ids,
    install_attention_calibration_hooks,
    install_calibration_hooks,
    load_calibration_corpus,
    load_calibration_messages,
    merge_attention_profile_samples,
    normalize_calibration_corpus,
    normalize_calibration_messages,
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
        self.rotary_emb = _TinyRotary()


class _TinyRotary(torch.nn.Module):
    def forward(
        self, value: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (int(value.shape[0]), int(positions.shape[1]), int(value.shape[-1]))
        return torch.ones(shape), torch.zeros(shape)


class _TinyQwen(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=4,
            num_attention_heads=1,
            num_key_value_heads=1,
            num_hidden_layers=1,
            rope_theta=10000.0,
            rope_scaling=None,
        )
        self.model = _TinyBackbone()
        self.lm_head = torch.nn.Linear(4, 8, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        value = self.model.embed_tokens(token_ids)
        self.model.rotary_emb(
            value, torch.arange(value.shape[1], dtype=torch.long).view(1, -1)
        )
        for layer in self.model.layers:
            value = layer(value)[0]
        return self.lm_head(self.model.norm(value))


class Qwen25W4A8CalibrationTests(unittest.TestCase):
    def test_default_calibration_messages_preserve_single_turn_contract(self) -> None:
        messages = normalize_calibration_messages(None)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[-1]["content"], "你好")

    def test_multiturn_calibration_messages_end_at_generation_boundary(self) -> None:
        transcript = [
            {"role": "system", "content": "你是一个助手。"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！有什么可以帮助你？"},
            {"role": "user", "content": "介绍一下人工智能。"},
        ]
        self.assertEqual(normalize_calibration_messages(transcript), transcript)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "messages.json"
            path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_calibration_messages(path), transcript)

    def test_versioned_calibration_corpus_preserves_independent_samples(self) -> None:
        first = [{"role": "user", "content": "你好"}]
        second = [
            {"role": "system", "content": "请保留上下文。"},
            {"role": "user", "content": "记住314159。"},
            {"role": "assistant", "content": "已记住。"},
            {"role": "user", "content": "数字是什么？"},
        ]
        document = {
            "format": CALIBRATION_CORPUS_FORMAT,
            "samples": [first, second],
        }
        self.assertEqual(normalize_calibration_corpus(document), [first, second])
        # The already-normalized representation is accepted by calibrate too.
        self.assertEqual(normalize_calibration_corpus([first, second]), [first, second])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "corpus.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_calibration_corpus(path), [first, second])

    def test_legacy_transcript_is_one_calibration_corpus_sample(self) -> None:
        transcript = [{"role": "user", "content": "你好"}]
        self.assertEqual(normalize_calibration_corpus(transcript), [transcript])

    def test_rejects_empty_or_unknown_calibration_corpus(self) -> None:
        invalid = (
            {"format": CALIBRATION_CORPUS_FORMAT, "samples": []},
            {"format": "unknown", "samples": [[{"role": "user", "content": "你好"}]]},
            {"format": CALIBRATION_CORPUS_FORMAT, "samples": [], "extra": True},
        )
        for document in invalid:
            with self.subTest(document=document):
                with self.assertRaises(Qwen25CalibrationError):
                    normalize_calibration_corpus(document)

    def test_rejects_invalid_calibration_message_order(self) -> None:
        invalid = (
            [],
            [{"role": "assistant", "content": "越过用户消息"}],
            [{"role": "user", "content": "你好"}, {"role": "user", "content": "重复"}],
            [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "回答"}],
            [{"role": "user", "content": ""}],
            [{"role": "user", "content": "你好", "extra": "bad"}],
        )
        for transcript in invalid:
            with self.subTest(transcript=transcript):
                with self.assertRaises(Qwen25CalibrationError):
                    normalize_calibration_messages(transcript)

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
            if entry["role"] in (
                "quantized_linear_input",
                "quantized_linear_output",
            ):
                channels = entry["channel_statistics"]
                self.assertEqual(channels["axis"], -1)
                self.assertEqual(channels["count"], entry["shape"][-1])
                self.assertEqual(
                    len(channels["symmetric_int8_scale_candidate"]),
                    channels["count"],
                )
                self.assertFalse(channels["runtime_selected"])
            else:
                self.assertNotIn("channel_statistics", entry)

    def test_linear_channel_statistics_accumulate_elementwise_ranges(self) -> None:
        recorder = ActivationRangeRecorder()
        recorder.observe(
            "model.layers.0.self_attn.q_proj.output",
            "quantized_linear_output",
            torch.tensor([[[-2.0, 1.0], [3.0, -4.0]]]),
        )
        recorder.observe(
            "model.layers.0.self_attn.q_proj.output",
            "quantized_linear_output",
            torch.tensor([[[-5.0, 2.0], [1.0, 6.0]]]),
        )
        profile = recorder.tensor_profiles(headroom=1.0)[0]
        channels = profile["channel_statistics"]
        self.assertEqual(channels["minimum"], [-5.0, -4.0])
        self.assertEqual(channels["maximum"], [3.0, 6.0])
        self.assertEqual(channels["absolute_maximum"], [5.0, 6.0])
        self.assertAlmostEqual(
            channels["symmetric_int8_scale_candidate"][0], 5.0 / 127.0
        )
        self.assertAlmostEqual(
            channels["symmetric_int8_scale_candidate"][1], 6.0 / 127.0
        )
        self.assertEqual(profile["observation_count"], 2)

    def test_activation_ranges_accept_different_prompt_lengths(self) -> None:
        recorder = ActivationRangeRecorder()
        recorder.observe(
            "model.layers.0.self_attn.q_proj.input",
            "quantized_linear_input",
            torch.tensor([[[-2.0, 1.0], [3.0, -4.0]]]),
        )
        recorder.observe(
            "model.layers.0.self_attn.q_proj.input",
            "quantized_linear_input",
            torch.tensor([[[-5.0, 6.0]]]),
        )
        profile = recorder.tensor_profiles(headroom=1.0)[0]
        self.assertEqual(profile["shape"], [1, 2, 2])
        self.assertEqual(profile["observation_count"], 2)
        self.assertEqual(profile["channel_statistics"]["minimum"], [-5.0, -4.0])
        self.assertEqual(profile["channel_statistics"]["maximum"], [3.0, 6.0])

    def test_attention_profiles_merge_independent_prompt_ranges(self) -> None:
        def tensor(low: float, high: float, dtype: str) -> dict[str, object]:
            return {
                "minimum": low,
                "maximum": high,
                "absolute_maximum": max(abs(low), abs(high)),
                "observed_element_count": 4,
                "quantization": {"dtype": dtype, "scale": 1.0, "zero_point": 0},
                "shape": [1, 1, 4],
                "source_dtype": "float32",
            }

        def layer(scale: float, length: int) -> dict[str, object]:
            tensors = {
                role: tensor(-scale, scale, "int8" if role == "pv_context" else "int16")
                for role in (
                    "query_post_rope",
                    "key_post_rope",
                    "qk_score",
                    "softmax_probability",
                    "pv_context",
                )
            }
            for value in tensors.values():
                value["shape"] = [1, length, 4]
            tensors["softmax_probability"]["minimum"] = 0.0
            tensors["softmax_probability"]["maximum"] = 1.0
            return {
                "context_consistency_max_abs_error": scale / 1000.0,
                "head_dimension": 4,
                "key_value_heads": 1,
                "layer": 0,
                "query_heads": 1,
                "sequence_length": length,
                "tensors": tensors,
            }

        merged = merge_attention_profile_samples(
            [[layer(1.0, 2)], [layer(3.0, 5)]], 1.0
        )
        self.assertEqual(merged[0]["calibration_sample_count"], 2)
        self.assertEqual(merged[0]["sequence_length"], 5)
        self.assertEqual(merged[0]["tensors"]["qk_score"]["maximum"], 3.0)
        self.assertAlmostEqual(
            merged[0]["tensors"]["qk_score"]["quantization"]["scale"],
            3.0 / 32767.0,
        )
        self.assertAlmostEqual(
            merged[0]["tensors"]["softmax_probability"]["quantization"]["scale"],
            1.0 / 32767.0,
        )

    def test_nonfinite_hook_value_is_rejected(self) -> None:
        recorder = ActivationRangeRecorder()
        with self.assertRaisesRegex(Qwen25CalibrationError, "NaN or infinity"):
            recorder.observe("bad", "fixture", torch.tensor([float("inf")]))

    def test_attention_profiles_cover_fixed_causal_quantization(self) -> None:
        config = SimpleNamespace(
            hidden_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            rope_theta=10000.0,
            rope_scaling=None,
        )
        query = torch.tensor(
            [[[0.5, -1.0, 0.25, 0.75], [1.0, 0.5, -0.5, 0.25], [-0.5, 1.0, 0.75, -0.25]]]
        )
        key = torch.tensor(
            [[[0.25, -0.75], [1.0, 0.5], [-0.25, 0.75]]]
        )
        value = torch.tensor(
            [[[1.0, -0.5], [0.25, 0.75], [-0.75, 0.5]]]
        )

        head_dimension = 2
        positions = torch.arange(3, dtype=torch.float32)
        dimensions = torch.arange(0, head_dimension, 2, dtype=torch.float32)
        frequencies = torch.outer(
            positions, 1.0 / (config.rope_theta ** (dimensions / head_dimension))
        )
        rope = torch.cat((frequencies, frequencies), dim=-1).view(1, 1, 3, 2)

        def rotate_half(current: torch.Tensor) -> torch.Tensor:
            return torch.cat((-current[..., 1:], current[..., :1]), dim=-1)

        query_heads = query.view(1, 3, 2, 2).transpose(1, 2)
        key_head = key.view(1, 3, 1, 2).transpose(1, 2)
        query_rope = query_heads * torch.cos(rope) + rotate_half(query_heads) * torch.sin(rope)
        key_rope = key_head * torch.cos(rope) + rotate_half(key_head) * torch.sin(rope)
        scores = torch.matmul(
            query_rope, key_rope.repeat_interleave(2, dim=1).transpose(2, 3)
        ) / math.sqrt(2)
        mask = torch.tril(torch.ones((3, 3), dtype=torch.bool)).view(1, 1, 3, 3)
        probabilities = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        context = torch.matmul(
            probabilities,
            value.view(1, 3, 1, 2).transpose(1, 2).repeat_interleave(2, dim=1),
        ).transpose(1, 2).contiguous().view(1, 3, 4)

        recorder = AttentionRangeRecorder()
        recorder.observe(0, "query_projection", query)
        recorder.observe(0, "key_projection", key)
        recorder.observe(0, "value_projection", value)
        recorder.observe(0, "context", context)
        recorder.observe_position_embeddings(
            (torch.cos(rope.squeeze(1)), torch.sin(rope.squeeze(1)))
        )
        profiles = recorder.layer_profiles(config, headroom=1.05)

        self.assertEqual(len(profiles), 1)
        profile = profiles[0]
        self.assertEqual(profile["sequence_length"], 3)
        self.assertLessEqual(profile["context_consistency_max_abs_error"], 1.0e-7)
        tensors = profile["tensors"]
        self.assertEqual(
            set(tensors),
            {
                "query_post_rope",
                "key_post_rope",
                "qk_score",
                "softmax_probability",
                "pv_context",
            },
        )
        self.assertEqual(tensors["qk_score"]["observed_element_count"], 12)
        self.assertEqual(tensors["softmax_probability"]["observed_element_count"], 12)
        self.assertEqual(
            tensors["softmax_probability"]["quantization"]["scale"],
            struct.unpack("<f", struct.pack("<f", 1.0 / 32767.0))[0],
        )
        self.assertEqual(tensors["pv_context"]["quantization"]["dtype"], "int8")
        for tensor in tensors.values():
            self.assertEqual(tensor["quantization"]["zero_point"], 0)
            self.assertGreater(tensor["quantization"]["scale"], 0.0)
        document = {
            "attention": {
                "format": ATTENTION_FORMAT,
                "format_version": ATTENTION_FORMAT_VERSION,
                "execution_contract": {"runtime_dynamic_scale": False},
                "layers": profiles,
            }
        }
        scales = attention_static_scales(document, 0)
        self.assertEqual(scales["qk_score"], tensors["qk_score"]["quantization"]["scale"])
        dynamic = json.loads(json.dumps(document))
        dynamic["attention"]["execution_contract"]["runtime_dynamic_scale"] = True
        with self.assertRaisesRegex(Qwen25CalibrationError, "forbid dynamic scale"):
            attention_static_scales(dynamic, 0)

    def test_attention_hooks_capture_projection_and_context_roles(self) -> None:
        torch.manual_seed(29)
        model = _TinyQwen().eval()
        recorder = AttentionRangeRecorder()
        handles = install_attention_calibration_hooks(model, recorder)
        try:
            with torch.inference_mode():
                model(torch.tensor([[1, 2, 3]], dtype=torch.long))
        finally:
            remove_calibration_hooks(handles)
        self.assertEqual(
            set(recorder._layers[0]),
            {"query_projection", "key_projection", "value_projection", "context"},
        )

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
