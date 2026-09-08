from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_gguf


def gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def q4_block(scale: float, values: list[int]) -> bytes:
    result = bytearray(18)
    struct.pack_into("<e", result, 0, scale)
    for index in range(16):
        result[2 + index] = (
            ((values[index] + 8) & 15)
            | (((values[index + 16] + 8) & 15) << 4)
        )
    return bytes(result)


def q6_block(seed: int) -> bytes:
    result = bytearray(210)
    for index in range(128):
        result[index] = (seed * 17 + index * 29) & 0xFF
    for index in range(64):
        result[128 + index] = (seed * 23 + index * 11) & 0xFF
    for index in range(16):
        result[192 + index] = (seed * 7 + index * 13 + 128) & 0xFF
    struct.pack_into("<e", result, 208, 0.03125 * (seed + 1))
    return bytes(result)


class LFM2GGUFTests(unittest.TestCase):
    def test_minimal_gguf_v3_tensor_table(self) -> None:
        tensor_data = q4_block(0.5, list(range(-8, 8)) * 2)
        header = bytearray(b"GGUF")
        header += struct.pack("<IQQ", 3, 1, 2)
        header += gguf_string("general.architecture")
        header += struct.pack("<I", lfm2_gguf.GGUF_VALUE_STRING)
        header += gguf_string("lfm2")
        header += gguf_string("general.alignment")
        header += struct.pack("<II", lfm2_gguf.GGUF_VALUE_UINT32, 32)
        header += gguf_string("weight")
        header += struct.pack(
            "<IQQIQ",
            2,
            32,
            1,
            lfm2_gguf.GGML_TYPE_Q4_0,
            0,
        )
        header += bytes((-len(header)) % 32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            path.write_bytes(header + tensor_data)
            model = lfm2_gguf.read_gguf(path)
            self.assertEqual(model.metadata["general.architecture"], "lfm2")
            tensor = model.tensor("weight")
            self.assertEqual(tensor.dimensions, (32, 1))
            self.assertEqual(tensor.byte_count, 18)
            self.assertEqual(
                lfm2_gguf.read_tensor_bytes(path, model, "weight"), tensor_data
            )
            self.assertEqual(
                lfm2_gguf.model_summary(path)["quantization_policy"]["default"],
                "preserve_native",
            )
            self.assertEqual(
                lfm2_gguf.model_summary(path)["quantization_policy"]["q6_k_direct"],
                "lossless_repack_codes_preserve_subgroup_scales",
            )

    def test_q4_0_transpose_preserves_codes_and_scales(self) -> None:
        k, n = 32, 17
        raw = bytearray()
        source_values: list[list[int]] = []
        for column in range(n):
            values = [((column * 3 + index * 5) & 15) - 8 for index in range(k)]
            source_values.append(values)
            raw += q4_block(0.25 + column * 0.125, values)
        packed = lfm2_gguf.pack_q4_0_direct_w4a8(bytes(raw), k, n)
        self.assertEqual(len(packed.weight_bytes), 2 * 4 * 64)
        self.assertEqual(len(packed.scale_bytes), 2 * 64)
        for column in range(n):
            tile = column // 16
            tile_column = column % 16
            for row in range(k):
                group = row // 8
                lane = row % 8
                offset = (tile * 4 + group) * 64 + lane * 8 + tile_column // 2
                code = (
                    packed.weight_bytes[offset] >> (4 * (tile_column & 1))
                ) & 15
                self.assertEqual(code, source_values[column][row] & 15)
            scale_offset = packed.scale_record_offset(0, tile) + tile_column * 4
            scale = struct.unpack_from("<f", packed.scale_bytes, scale_offset)[0]
            self.assertEqual(scale, 0.25 + column * 0.125)
        self.assertEqual(packed.weight_bytes[-1] >> 4, 0)
        self.assertEqual(struct.unpack_from("<f", packed.scale_bytes, 124)[0], 0.0)

    def test_q4_0_reference_encoder_has_bounded_error(self) -> None:
        values = [math.sin(index * 0.37) * 2.5 for index in range(32)]
        encoded = lfm2_gguf.encode_q4_0_block(values)
        scale, quants = lfm2_gguf.decode_q4_0_block(encoded)
        reconstructed = [scale * value for value in quants]
        self.assertLessEqual(
            max(abs(actual - expected) for actual, expected in zip(reconstructed, values)),
            abs(scale) * 1.01,
        )

    def test_native_quantization_is_default_policy(self) -> None:
        q4_values = [((index * 5) & 15) - 8 for index in range(32)]
        native = lfm2_gguf.prepare_direct_w4a8(
            q4_block(0.25, q4_values),
            lfm2_gguf.GGML_TYPE_Q4_0,
            32,
            1,
        )
        self.assertEqual(
            native.quantization_origin,
            lfm2_gguf.QUANTIZATION_ORIGIN_NATIVE_Q4_0,
        )

        q6_zero = bytearray(210)
        struct.pack_into("<e", q6_zero, 208, 0.0)
        with self.assertRaisesRegex(lfm2_gguf.GGUFError, "preserved by default"):
            lfm2_gguf.prepare_direct_w4a8(
                bytes(q6_zero),
                lfm2_gguf.GGML_TYPE_Q6_K,
                256,
                1,
            )

        experimental = lfm2_gguf.prepare_direct_w4a8(
            bytes(q6_zero),
            lfm2_gguf.GGML_TYPE_Q6_K,
            256,
            1,
            allow_q6_k_requantization=True,
        )
        self.assertEqual(
            experimental.quantization_origin,
            lfm2_gguf.QUANTIZATION_ORIGIN_EXPERIMENTAL_Q6_K_TO_Q4_0,
        )

    def test_native_q4_linear_plan_keeps_block_and_alignment_boundaries(
        self,
    ) -> None:
        plan = lfm2_gguf.plan_native_q4_w4a8_linear(4608, 17)
        self.assertEqual(len(plan), 4)
        self.assertEqual(
            [(step.n_start, step.k_start, step.k_length) for step in plan],
            [
                (0, 0, 4096),
                (16, 0, 4096),
                (0, 4096, 512),
                (16, 4096, 512),
            ],
        )
        self.assertEqual(plan[0].weight_byte_offset, 0)
        self.assertEqual(plan[1].weight_byte_offset, 4608 * 8)
        self.assertEqual(plan[2].weight_byte_offset, 4096 * 8)
        self.assertEqual(plan[3].weight_byte_offset, (4608 + 4096) * 8)
        self.assertEqual(plan[0].scale_byte_offset, 0)
        self.assertEqual(plan[1].scale_byte_offset, 144 * 64)
        self.assertEqual(plan[2].scale_byte_offset, 128 * 64)
        self.assertEqual(plan[3].scale_byte_offset, (144 + 128) * 64)
        self.assertEqual(plan[0].partial_bytes, 128 * 64)
        self.assertEqual(plan[2].partial_bytes, 16 * 64)
        first_reductions = lfm2_gguf.plan_native_q4_reduction_batches(plan[0])
        self.assertEqual(len(first_reductions), 4)
        self.assertEqual([batch.rows for batch in first_reductions], [32] * 4)
        self.assertEqual(
            [batch.partial_byte_offset for batch in first_reductions],
            [0, 32 * 64, 64 * 64, 96 * 64],
        )
        self.assertEqual(
            [batch.scale_byte_offset for batch in first_reductions],
            [0, 32 * 64, 64 * 64, 96 * 64],
        )
        tail_reductions = lfm2_gguf.plan_native_q4_reduction_batches(plan[2])
        self.assertEqual(len(tail_reductions), 1)
        self.assertEqual(tail_reductions[0].rows, 16)
        self.assertEqual(tail_reductions[0].k_block_start, 128)
        for step in plan:
            self.assertEqual(step.activation_byte_offset % 64, 0)
            self.assertEqual(step.weight_byte_offset % 64, 0)
            self.assertEqual(step.scale_byte_offset % 64, 0)

    def test_q6_k_direct_layout_preserves_codes_and_native_scales(self) -> None:
        k, n = 256, 17
        source = [q6_block(column) for column in range(n)]
        components = [
            lfm2_gguf.decode_q6_k_block_components(block) for block in source
        ]
        packed = lfm2_gguf.pack_q6_k_direct_w6a8(b"".join(source), k, n)
        self.assertEqual(
            packed.quantization_origin,
            lfm2_gguf.QUANTIZATION_ORIGIN_NATIVE_Q6_K,
        )
        self.assertEqual(len(packed.weight_bytes), 2 * 64 * 64)
        self.assertEqual(len(packed.scale_bytes), 2 * 16 * 64)
        for column in range(n):
            tile = column // 16
            tile_column = column % 16
            delta, scales, quants = components[column]
            for row in range(k):
                group = row // 4
                lane = row % 4
                offset = (tile * 64 + group) * 64 + lane * 16 + tile_column
                code = packed.weight_bytes[offset]
                self.assertEqual(code & 0x3F, quants[row] & 0x3F)
                self.assertEqual(code & 0xC0, 0)
            for subgroup in range(16):
                offset = packed.scale_record_offset(subgroup, tile) + tile_column * 4
                actual = packed.scale_bytes[offset : offset + 4]
                expected = struct.pack("<f", delta * scales[subgroup])
                self.assertEqual(actual, expected)
        self.assertEqual(packed.weight_bytes[-1], 0)
        self.assertEqual(struct.unpack_from("<f", packed.scale_bytes, 2044)[0], 0.0)

    def test_native_q6_linear_plan_batches_sixteen_k_scale_groups(self) -> None:
        plan = lfm2_gguf.plan_native_q6_w6a8_linear(
            1024, 17, maximum_matrix_k=512
        )
        self.assertEqual(
            [(step.n_start, step.k_start, step.k_length) for step in plan],
            [(0, 0, 512), (16, 0, 512), (0, 512, 512), (16, 512, 512)],
        )
        self.assertEqual(
            [step.weight_byte_offset for step in plan],
            [0, 256 * 64, 128 * 64, 384 * 64],
        )
        self.assertEqual(
            [step.scale_byte_offset for step in plan],
            [0, 64 * 64, 32 * 64, 96 * 64],
        )
        self.assertEqual(
            [step.activation_byte_offset for step in plan],
            [0, 0, 1024, 1024],
        )
        for step in plan:
            self.assertEqual(step.partial_group_count, 32)
            self.assertEqual(step.partial_bytes, 32 * 64)
            batches = lfm2_gguf.plan_native_q6_reduction_batches(step)
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0].rows, 32)
            self.assertEqual(step.activation_byte_offset % 64, 0)
            self.assertEqual(step.weight_byte_offset % 64, 0)
            self.assertEqual(step.scale_byte_offset % 64, 0)

        automatic = lfm2_gguf.plan_native_q6_w6a8_linear(4096, 16)
        self.assertEqual(
            [(step.k_start, step.k_length) for step in automatic],
            [(0, 2048), (2048, 2048)],
        )


if __name__ == "__main__":
    unittest.main()
