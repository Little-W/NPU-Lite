from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import integer_requant


class IntegerRequantTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
