from __future__ import annotations

import hashlib
import struct
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import integer_requant


class IntegerRequantTests(unittest.TestCase):
    def test_q15_rope_headroom_covers_every_int16_input(self) -> None:
        plan = integer_requant.prepare_q15_rope_input_parameters(0.01, 0.01)
        self.assertEqual(plan.input_limit, 23169)
        self.assertEqual(plan.requant.output_multiplier, 23169 << 16)
        self.assertEqual(plan.requant.output_shift, 0)
        self.assertEqual(plan.requant.activation_min, -32768)
        self.assertEqual(plan.requant.activation_max, 32767)
        codes = [integer_requant.reference_qrequant(value, plan.requant)
                 for value in range(-32768, 32768)]
        self.assertEqual(codes, sorted(codes))
        self.assertGreaterEqual(min(codes), -23169)
        self.assertLessEqual(max(codes), 23169)
        # A real Q15 rotation can saturate without headroom. Even the worst
        # protected signs fit before output clamping, not just after it.
        for cosine, sine in ((23171, 23170), (23171, -23170),
                             (-32768, 0), (0, -32768)):
            for left in (min(codes), max(codes)):
                for right in (min(codes), max(codes)):
                    for value in (left*cosine-right*sine, right*cosine+left*sine):
                        self.assertLessEqual(abs(value), 1073725439)
        self.assertGreater(32767*23170-(-32768)*23170, 1073725439)

    def test_q15_rope_arbitrary_coefficients_and_coarser_scale(self) -> None:
        plan = integer_requant.prepare_q15_rope_input_parameters(
            0.125, 0.125, coefficient_l1_bound=65536
        )
        self.assertEqual(plan.input_limit, 16383)
        for value in range(-32768, 32768):
            self.assertLessEqual(abs(integer_requant.reference_qrequant(value, plan.requant)), 16383)
        coarser = integer_requant.prepare_q15_rope_input_parameters(0.01, 0.25)
        self.assertEqual(coarser.output_scale, 0.25)
        for bound in (0, 65537, True):
            with self.assertRaises(integer_requant.IntegerRequantError):
                integer_requant.prepare_q15_rope_input_parameters(1, 1, coefficient_l1_bound=bound)
        for scale in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(integer_requant.IntegerRequantError):
                integer_requant.prepare_q15_rope_input_parameters(scale, 1)

    def test_int8_add_parameters_match_reference_scaling(self) -> None:
        params = integer_requant.prepare_qadd_parameters(
            0.5,
            3,
            0.25,
            1,
            1.0,
            0,
            "int8",
        )
        self.assertEqual(params.input0_multiplier, 1 << 30)
        self.assertEqual(params.input1_multiplier, 1 << 30)
        self.assertEqual(params.output_multiplier, 1 << 30)
        self.assertEqual(params.input0_shift, 0)
        self.assertEqual(params.input1_shift, -1)
        self.assertEqual(params.output_shift, -19)
        self.assertEqual(params.left_shift, 20)
        samples = [
            (-128, -128, -98),
            (-10, 5, -6),
            (3, 10, 2),
            (20, -20, 3),
            (127, 127, 94),
        ]
        self.assertEqual(
            [
                integer_requant.reference_qadd(left, right, params)
                for left, right, _ in samples
            ],
            [expected for _, _, expected in samples],
        )

    def test_int16_add_uses_general_left_shift_and_activation_clamp(self) -> None:
        params = integer_requant.prepare_qadd_parameters(
            0.0078125,
            0,
            0.00390625,
            0,
            0.015625,
            0,
            "int16",
            activation_min=-64,
            activation_max=64,
        )
        self.assertEqual(params.left_shift, 15)
        self.assertEqual(
            integer_requant.reference_qadd(-32768, -32768, params),
            -64,
        )
        self.assertEqual(
            integer_requant.reference_qadd(32767, 32767, params),
            64,
        )

    def test_parameter_record_is_little_endian_and_64_bytes(self) -> None:
        params = integer_requant.prepare_qadd_parameters(
            0.5, 3, 0.25, 1, 1.0, 0, "int8"
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x31444151)
        self.assertEqual(struct.unpack("<i", encoded[4:8])[0], -3)
        self.assertEqual(encoded[-12:], bytes(12))

    def test_int8_mul_uses_general_tflite_multiplier(self) -> None:
        params = integer_requant.prepare_qmul_parameters(
            0.3,
            -3,
            0.25,
            5,
            0.05,
            -7,
            "int8",
        )
        self.assertEqual(params.input0_offset, 3)
        self.assertEqual(params.input1_offset, -5)
        self.assertEqual(params.output_multiplier, 1610612736)
        self.assertEqual(params.output_shift, 1)
        self.assertEqual(
            [
                integer_requant.reference_qmul(left, right, params)
                for left, right in ((-10, 5), (3, 10), (20, -20), (127, -128))
            ],
            [-7, 38, -128, -128],
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x314C4D51)
        self.assertEqual(encoded[32:], bytes(32))

    def test_int32_accumulator_requantization_is_tflite_exact(self) -> None:
        params = integer_requant.prepare_qrequant_parameters(
            0.25,
            0.5,
            -3,
            "int8",
            activation_min=-10,
            activation_max=10,
        )
        self.assertEqual(params.output_multiplier, 1 << 30)
        self.assertEqual(params.output_shift, 0)
        self.assertEqual(
            [
                integer_requant.reference_qrequant(value, params)
                for value in (-20, -5, -1, 0, 1, 5, 20)
            ],
            [-10, -5, -3, -3, -2, 0, 7],
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x31515251)
        self.assertEqual(encoded[24:], bytes(40))

    def test_requantization_rejects_left_shift(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "less than one",
        ):
            integer_requant.prepare_qrequant_parameters(
                1.0, 0.5, 0, "int8"
            )

    def test_narrow_input_requantization_allows_safe_left_shift(self) -> None:
        params = integer_requant.prepare_qrequant_parameters(
            1.0,
            1.0 / 258.0,
            0,
            "int16",
            input_dtype="int8",
        )
        self.assertGreater(params.output_shift, 0)
        self.assertEqual(integer_requant.reference_qrequant(1, params), 258)
        self.assertEqual(integer_requant.reference_qrequant(-120, params), -30960)

    def test_int32_accumulator_requantizes_to_int4_limits(self) -> None:
        params = integer_requant.prepare_qrequant_parameters(
            0.25, 1.0, 0, "int4"
        )
        self.assertEqual(params.activation_min, -8)
        self.assertEqual(params.activation_max, 7)
        self.assertEqual(
            [
                integer_requant.reference_qrequant(value, params)
                for value in (-100, -16, -1, 0, 1, 16, 100)
            ],
            [-8, -4, 0, 0, 1, 4, 7],
        )

    def test_fp32_requant_record_matches_hardware_layout(self) -> None:
        params = integer_requant.prepare_qfp32_requant_parameters(
            0.5,
            1,
            "int8",
            activation_min=-2,
            activation_max=4,
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x31524651)
        self.assertEqual(struct.unpack("<f", encoded[4:8])[0], 0.5)
        self.assertEqual(struct.unpack("<i", encoded[8:12])[0], 1)
        self.assertEqual(struct.unpack("<i", encoded[12:16])[0], -2)
        self.assertEqual(struct.unpack("<i", encoded[16:20])[0], 4)
        self.assertEqual(encoded[20:], bytes(44))

    def test_fp32_requant_uses_int4_limits(self) -> None:
        params = integer_requant.prepare_qfp32_requant_parameters(
            1.0, 0, "int4"
        )
        self.assertEqual(params.activation_min, -8)
        self.assertEqual(params.activation_max, 7)
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "output_zero_point",
        ):
            integer_requant.prepare_qfp32_requant_parameters(
                1.0, 8, "int4"
            )

    def test_mul_rejects_unsafe_or_asymmetric_int16_parameters(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "symmetric zero points",
        ):
            integer_requant.prepare_qmul_parameters(
                0.1, 1, 0.1, 0, 0.1, 0, "int16"
            )
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "overflow",
        ):
            integer_requant.prepare_qmul_parameters(
                1.0, 0, 1.0, 0, 1.0e-5, 0, "int8"
            )

    def test_invalid_scale_and_zero_point_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "input0_scale",
        ):
            integer_requant.prepare_qadd_parameters(
                0.0, 0, 0.25, 0, 1.0, 0, "int8"
            )
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "input1_zero_point",
        ):
            integer_requant.prepare_qadd_parameters(
                0.5, 0, 0.25, 128, 1.0, 0, "int8"
            )

    def test_quantized_activation_record_preserves_float_and_zero_points(
        self,
    ) -> None:
        params = integer_requant.prepare_qactivation_parameters(
            0.125,
            -7,
            1.0 / 256.0,
            -128,
            "int8",
            clip_min=-8.0,
            clip_max=8.0,
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x31544151)
        self.assertEqual(struct.unpack("<f", encoded[4:8])[0], 0.125)
        self.assertEqual(struct.unpack("<f", encoded[8:12])[0], 1.0 / 256.0)
        self.assertEqual(struct.unpack("<i", encoded[12:16])[0], -7)
        self.assertEqual(struct.unpack("<i", encoded[16:20])[0], -128)
        self.assertEqual(struct.unpack("<f", encoded[20:24])[0], -8.0)
        self.assertEqual(struct.unpack("<f", encoded[24:28])[0], 8.0)
        self.assertEqual(encoded[28:], bytes(36))

    def test_quantized_activation_lut_marker_is_explicit_and_layout_compatible(
        self,
    ) -> None:
        legacy = integer_requant.prepare_qactivation_parameters(
            0.125,
            -7,
            1.0 / 256.0,
            -128,
            "int8",
            clip_min=-8.0,
            clip_max=8.0,
        ).pack()
        lut = integer_requant.prepare_qactivation_parameters(
            0.125,
            -7,
            1.0 / 256.0,
            -128,
            "int8",
            clip_min=-8.0,
            clip_max=8.0,
            record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
        ).pack()

        self.assertEqual(struct.unpack("<I", legacy[:4])[0], 0x31544151)
        self.assertEqual(struct.unpack("<I", lut[:4])[0], 0x31544C51)
        self.assertEqual(len(lut), 64)
        self.assertEqual(lut[4:], legacy[4:])

    def test_quantized_activation_static_lut_matches_mode0_golden(self) -> None:
        params = integer_requant.prepare_qactivation_parameters(
            0.125,
            -7,
            1.0 / 256.0,
            -128,
            "int8",
            clip_min=-8.0,
            clip_max=8.0,
            record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
            lut_addr=0x8000,
        )
        encoded = params.pack()
        table = integer_requant.build_qactivation_silu_lut(params)

        self.assertEqual(struct.unpack_from("<I", encoded, 28)[0], 0x8000)
        self.assertEqual(len(table), 256)
        self.assertEqual(
            hashlib.sha256(table).hexdigest(),
            "eb71bb18e36e8c6cc1072fe60887a151f8e6254fd8ba9bb102d572ea53e5a8ee",
        )

    def test_qat1_rejects_static_lut_address(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "only valid for QLT1",
        ):
            integer_requant.prepare_qactivation_parameters(
                0.125,
                0,
                1.0 / 256.0,
                0,
                "int8",
                lut_addr=0x8000,
            )

    def test_quantized_activation_rejects_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "input_zero_point",
        ):
            integer_requant.prepare_qactivation_parameters(
                0.125, 128, 1.0 / 256.0, -128, "int8"
            )
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "clip bounds",
        ):
            integer_requant.prepare_qactivation_parameters(
                0.125,
                0,
                1.0 / 256.0,
                -128,
                "int8",
                clip_min=8.0,
                clip_max=-8.0,
            )

    def test_quantized_softmax_record_preserves_scale_and_zero_points(
        self,
    ) -> None:
        params = integer_requant.prepare_qsoftmax_parameters(
            0.3,
            -7,
            1.0 / 256.0,
            -128,
            "int8",
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x314D5351)
        self.assertAlmostEqual(struct.unpack("<f", encoded[4:8])[0], 0.3)
        self.assertEqual(struct.unpack("<f", encoded[8:12])[0], 1.0 / 256.0)
        self.assertEqual(struct.unpack("<i", encoded[12:16])[0], -7)
        self.assertEqual(struct.unpack("<i", encoded[16:20])[0], -128)
        self.assertEqual(encoded[20:], bytes(44))

    def test_quantized_softmax_rejects_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "output_scale",
        ):
            integer_requant.prepare_qsoftmax_parameters(
                0.3, -7, 0.0, -128, "int8"
            )

    def test_quantized_norm_record_preserves_all_numeric_parameters(self) -> None:
        params = integer_requant.prepare_qnorm_parameters(
            0.3,
            -7,
            0.02,
            3,
            0.04,
            -5,
            "int8",
            epsilon=1.0e-5,
            beta_scale=0.01,
            beta_zero_point=-2,
        )
        encoded = params.pack()
        self.assertEqual(len(encoded), 64)
        self.assertEqual(struct.unpack("<I", encoded[:4])[0], 0x314D4E51)
        self.assertAlmostEqual(struct.unpack("<f", encoded[4:8])[0], 0.3)
        self.assertAlmostEqual(struct.unpack("<f", encoded[8:12])[0], 0.02)
        self.assertAlmostEqual(struct.unpack("<f", encoded[12:16])[0], 0.01)
        self.assertAlmostEqual(struct.unpack("<f", encoded[16:20])[0], 0.04)
        self.assertAlmostEqual(struct.unpack("<f", encoded[20:24])[0], 1.0e-5)
        self.assertEqual(struct.unpack("<4i", encoded[24:40]), (-7, 3, -2, -5))
        self.assertEqual(encoded[40:], bytes(24))

        rms = integer_requant.prepare_qnorm_parameters(
            0.3, -7, 0.02, 3, 0.04, -5, "int8", epsilon=1.0e-6
        )
        self.assertEqual(rms.beta_scale, 0.0)
        self.assertEqual(rms.beta_zero_point, 0)

    def test_quantized_norm_rejects_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(
            integer_requant.IntegerRequantError,
            "epsilon",
        ):
            integer_requant.prepare_qnorm_parameters(
                0.3, -7, 0.02, 3, 0.04, -5, "int8", epsilon=0.0
            )


if __name__ == "__main__":
    unittest.main()
