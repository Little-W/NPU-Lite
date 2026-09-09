"""Unit and opt-in integration tests for the static LFM2 W4A8 CPU oracle.

The always-on cases validate the arithmetic contracts without a 219 MiB GGUF.
Set ``NPU_RUN_LFM2_STATIC_QUANT_REFERENCE=1`` on a machine holding the local
LFM checkpoint and calibrated static images to execute the real position-zero
embedding + complete layer-0/layer-1 oracle path.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import lfm2_static_quant_reference as oracle


def _shared_work() -> Path:
    for ancestor in (ROOT, *ROOT.parents):
        candidate = ancestor / ".work"
        if (
            candidate
            / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
        ).is_file():
            return candidate
    return ROOT.parent / ".work"


WORK = _shared_work()
MODEL = WORK / "models/lfm2_350m_qad/LFM2.5-350M-QAD-Q4_0.gguf"
PLAN = WORK / "lfm2_static_decode_t17_qlt1_20260909/lfm2.decode_t17.plan.json"
FIRST_LAYER_DIRECTORY = WORK / "lfm2_export_20260909"
FIRST_LAYER_PLAN = FIRST_LAYER_DIRECTORY / "lfm2.first_complete_layer.plan.json"
FIRST_LAYER_COMMANDS = FIRST_LAYER_DIRECTORY / "lfm2.first_complete_layer.cmd.bin"
FIRST_LAYER_WEIGHTS = FIRST_LAYER_DIRECTORY / "lfm2.first_complete_layer.weights.bin"
EMBEDDING = FIRST_LAYER_DIRECTORY / "lfm2.embedding.bin"
P0_DIRECTORY = WORK / "lfm2_cmodel_chat_qlt1_ordered_20260909"
P0_PLAN = P0_DIRECTORY / "shared_plan_qlt1.json"
P0_COMMANDS = P0_DIRECTORY / "position_00.cmd128.bin"
P0_STATE_INIT = (
    WORK
    / "lfm2_static_decode_t17_qlt1_20260909/lfm2.decode_t17.state_init.cmd128.bin"
)
P0_WEIGHTS = WORK / "lfm2_static_decode_t17_qlt1_20260909/lfm2.weights.bin"
P0_EMBEDDING = WORK / "lfm2_static_decode_t17_20260909/lfm2.embedding.bin"
P0_KV_ROPE = WORK / "lfm2_static_decode_t17_20260909/lfm2.kv_rope.bin"
RUN_REAL = os.environ.get("NPU_RUN_LFM2_STATIC_QUANT_REFERENCE") == "1"


def _complete_layer_artifacts_are_available() -> bool:
    return all(
        path.is_file()
        for path in (
            MODEL,
            FIRST_LAYER_PLAN,
            FIRST_LAYER_COMMANDS,
            FIRST_LAYER_WEIGHTS,
            EMBEDDING,
        )
    )


def _two_layer_artifacts_are_available() -> bool:
    return all(
        path.is_file()
        for path in (
            MODEL,
            P0_PLAN,
            P0_COMMANDS,
            P0_STATE_INIT,
            P0_WEIGHTS,
            P0_EMBEDDING,
            P0_KV_ROPE,
        )
    )


class LFM2StaticQuantReferenceTests(unittest.TestCase):
    def test_fp32_requantize_uses_nearest_even_and_int8_saturation(self) -> None:
        actual = oracle.fp32_requantize_int8(
            np.asarray([0.5, 1.5, -0.5, -1.5, 128.0, -129.0], dtype=np.float32),
            1.0,
        )
        np.testing.assert_array_equal(
            actual,
            np.asarray([0, 2, 0, -2, 127, -128], dtype=np.int8),
        )

    def test_symmetric_gamma_quantization_keeps_negative_limit_unused(self) -> None:
        codes, scale = oracle.symmetric_f32_int8_codes(
            np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        )
        self.assertEqual(scale, np.float32(2.0 / 127.0).item())
        np.testing.assert_array_equal(
            codes, np.asarray([-127, -64, 0, 64, 127], dtype=np.int8)
        )
        self.assertNotIn(-128, codes.tolist())

    def test_native_q6_embedding_expands_static_code_and_group_scale_order(self) -> None:
        block = bytearray(210)
        struct.pack_into("<16b", block, 192, *([1] * 16))
        struct.pack_into("<e", block, 208, 0.5)
        # All zero code bytes represent Q6 signed code -32.  With scale 0.5
        # every one of the 256 expanded values is exactly -16.
        actual = oracle.native_q6_embedding_row(bytes(block), 256)
        np.testing.assert_array_equal(
            actual, np.full(256, -16.0, dtype=np.float32)
        )

    def test_q4_w4a8_uses_int4_block_dot_and_folded_binary32_scale(self) -> None:
        low_codes = np.asarray([index & 0x0F for index in range(16)], dtype=np.uint8)
        high_codes = np.asarray(
            [(15 - index) & 0x0F for index in range(16)], dtype=np.uint8
        )
        raw = struct.pack("<e", 0.5) + bytes(low_codes | (high_codes << 4))
        inputs = np.arange(-16, 16, dtype=np.int8)
        actual = oracle.q4_w4a8_linear(raw, inputs, 0.25, k=32, n=1)
        expected_codes = np.concatenate((low_codes, high_codes)).astype(np.int16) - 8
        partial = int(np.sum(expected_codes * inputs.astype(np.int16), dtype=np.int32))
        expected = np.float32(np.float32(float(partial)) * np.float32(0.5 * 0.25))
        np.testing.assert_array_equal(actual, np.asarray([expected], dtype=np.float32))

    def test_rmsnorm_tracks_static_int8_scale_boundary(self) -> None:
        actual = oracle.rmsnorm_int8(
            np.asarray([1, -2], dtype=np.int8),
            0.5,
            np.asarray([2, -1], dtype=np.int8),
            0.25,
            0.25,
            0.25,
        )
        np.testing.assert_array_equal(actual, np.asarray([1, 1], dtype=np.int8))

    @unittest.skipUnless(
        RUN_REAL and MODEL.is_file() and PLAN.is_file(),
        "set NPU_RUN_LFM2_STATIC_QUANT_REFERENCE=1 with local LFM2 model/plan",
    )
    def test_real_position_zero_traces_embedding_and_complete_layer_zero(self) -> None:
        reference = oracle.StaticW4A8P0Oracle.from_plan_file(MODEL, PLAN)
        result = reference.run_position_zero(1)
        manifest = reference.trace_manifest()
        self.assertEqual(result.embedding_fp32.shape, (1024,))
        self.assertEqual(result.final_residual_fp32.shape, (1024,))
        self.assertEqual(result.final_residual_int8.shape, (1024,))
        self.assertEqual(result.shortconv_state_int32.shape, (4, 3, 256))
        self.assertFalse(manifest["scope"]["whole_model_equivalent"])
        names = [trace.name for trace in result.traces]
        self.assertIn("token_embedding", names)
        self.assertIn("layer_0_shortconv_output_requantize", names)
        self.assertIn("layer_0_ffn_residual", names)
        self.assertTrue(np.all(np.isfinite(result.final_residual_fp32)))

    @unittest.skipUnless(
        RUN_REAL and _complete_layer_artifacts_are_available(),
        "set NPU_RUN_LFM2_STATIC_QUANT_REFERENCE=1 with local LFM2 layer-0 artifacts",
    )
    def test_real_position_zero_buffers_match_complete_layer_cmodel_image(self) -> None:
        """Use the unchanged complete-layer CModel runner as a bytewise oracle.

        The runner executes the exported cmd128 image rather than duplicating
        the static schedule here.  A pass consequently ties every CPU-oracle
        boundary that reaches the final layer-0 residual to the existing
        compiler image and CModel execution path, while keeping this test's
        declared scope to one token at position zero.
        """

        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build/libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory(prefix="lfm2_static_w4a8_oracle_") as temporary:
            case = Path(temporary)
            reference = oracle.StaticW4A8P0Oracle.from_plan_file(
                MODEL, FIRST_LAYER_PLAN
            )
            reference.run_position_zero(1)
            trace_files = reference.dump_arrays(case / "oracle")
            runner = case / "lfm2_first_complete_layer_cmodel_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests/lfm2_first_complete_layer_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(FIRST_LAYER_COMMANDS),
                    str(EMBEDDING),
                    str(FIRST_LAYER_WEIGHTS),
                    str(case / "oracle" / trace_files["layer_0_ffn_residual.fp32"]),
                    str(case / "oracle" / trace_files["layer_0_ffn_residual"]),
                    str(
                        case
                        / "oracle"
                        / trace_files["layer_0_shortconv_state_update"]
                    ),
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn(
            "1024/1024 FP32 and INT8 outputs plus 3072/3072 state words correct",
            completed.stdout,
        )

    @unittest.skipUnless(
        RUN_REAL and _two_layer_artifacts_are_available(),
        "set NPU_RUN_LFM2_STATIC_QUANT_REFERENCE=1 with local p0 two-layer artifacts",
    )
    def test_real_position_zero_layer1_matches_continuous_cmodel_prefix(self) -> None:
        """Gate p0 layer 1 against the deployed ping-pong L1 ABI.

        Unlike the isolated layer-0 artifact, this uses the beginning of the
        real p0 static token image: state-init executes once, then the command
        prefix runs embedding, layer 0 and layer 1 in one CModel/L1/DDR
        session.  Layer 1 therefore receives the actual layer-0 residual in
        its L1 input slots, while its own independent ShortConv history starts
        from the session initializer's zero state.
        """

        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        repository = ROOT.parent
        cmodel = repository / "cmodel"
        library = cmodel / "build/libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        with tempfile.TemporaryDirectory(prefix="lfm2_static_w4a8_oracle_p0_") as temporary:
            case = Path(temporary)
            reference = oracle.StaticW4A8P0Oracle.from_plan_file(MODEL, P0_PLAN)
            result = reference.run_position_zero_through_layer1(1)
            trace_files = reference.dump_arrays(case / "oracle")
            self.assertEqual(result.layer0.final_residual_fp32.shape, (1024,))
            self.assertEqual(result.layer1_final_residual_fp32.shape, (1024,))
            self.assertEqual(result.layer1_shortconv_state_int32.shape, (4, 3, 256))
            self.assertIn(
                "layer_1_ffn_residual",
                [trace.name for trace in result.traces],
            )
            runner = case / "lfm2_p0_two_shortconv_layers_cmodel_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(cmodel / "include"),
                    str(ROOT / "tests/lfm2_p0_two_shortconv_layers_cmodel_runner.c"),
                    str(library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [
                    str(runner),
                    str(P0_STATE_INIT),
                    str(P0_COMMANDS),
                    str(P0_EMBEDDING),
                    str(P0_WEIGHTS),
                    str(P0_KV_ROPE),
                    "1",
                    str(case / "oracle" / trace_files["layer_0_ffn_residual.fp32"]),
                    str(case / "oracle" / trace_files["layer_0_ffn_residual"]),
                    str(
                        case
                        / "oracle"
                        / trace_files["layer_0_shortconv_state_update"]
                    ),
                    str(case / "oracle" / trace_files["layer_1_ffn_residual.fp32"]),
                    str(case / "oracle" / trace_files["layer_1_ffn_residual"]),
                    str(
                        case
                        / "oracle"
                        / trace_files["layer_1_shortconv_state_update"]
                    ),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        self.assertIn(
            "layer0 and layer1 1024/1024 FP32/INT8 plus 3072/3072 state words correct",
            completed.stdout,
        )


if __name__ == "__main__":
    unittest.main()
