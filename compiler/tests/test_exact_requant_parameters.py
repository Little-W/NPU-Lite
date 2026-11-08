import struct
import unittest
from compiler.traditional.integer_requant import (
    prepare_qfp32_requant_parameters, IntegerRequantError,
)


class ExactRequantParametersTests(unittest.TestCase):
    def test_legacy_and_exact_records_are_explicit_and_same_size(self):
        for dtype in ('int8', 'int16'):
            old = prepare_qfp32_requant_parameters(0.3, 0, dtype).pack()
            new = prepare_qfp32_requant_parameters(0.3, 0, dtype, exact=True).pack()
            self.assertEqual(len(old), 64)
            self.assertEqual(len(new), 64)
            self.assertEqual(struct.unpack_from('<I', old)[0], 0x31524651)
            self.assertEqual(struct.unpack_from('<I', new)[0], 0x32524651)
            self.assertEqual(old[4:], new[4:])

    def test_no_int4_or_implicit_non_boolean_mode(self):
        for dtype, exact in (('int4', True), ('int16', 2)):
            with self.assertRaises(IntegerRequantError):
                prepare_qfp32_requant_parameters(0.3, 0, dtype, exact=exact)

    def test_scale_must_remain_positive_finite_after_fp32_serialization(self):
        for scale in (1e-50, 1e40):
            with self.assertRaises(IntegerRequantError):
                prepare_qfp32_requant_parameters(scale, 0, 'int8', exact=True)
        record = prepare_qfp32_requant_parameters(2.0**-149, 0, 'int16', exact=True).pack()
        self.assertEqual(struct.unpack_from('<I', record, 4)[0], 1)


if __name__ == '__main__':
    unittest.main()
