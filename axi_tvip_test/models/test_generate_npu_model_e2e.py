#!/usr/bin/env python3
"""Focused checks for generated instruction validation."""

from __future__ import annotations

import unittest

from generate_npu_model_e2e import (
    dtype_signed_values,
    engine_for_opcode,
    validate_command_encoding,
)


def make_command(opcode: int, dtype_code: int, payload: int = 0) -> int:
    return (opcode << 122) | (dtype_code << 80) | payload


class CommandEncodingTest(unittest.TestCase):
    def test_supported_dtype_codes_are_accepted(self) -> None:
        for dtype_code in (1, 2, 3):
            with self.subTest(dtype_code=dtype_code):
                validate_command_encoding(
                    make_command(16, dtype_code),
                    0,
                )

    def test_reserved_dtype_code_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "reserved dtype code 0"):
            validate_command_encoding(make_command(16, 0), 4)

    def test_dma_reserved_bits_are_rejected(self) -> None:
        for opcode in (5, 6):
            for payload in (1, 2, 3):
                with self.subTest(opcode=opcode, payload=payload):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        r"reserved bits \[1:0\]",
                    ):
                        validate_command_encoding(
                            make_command(opcode, 1, payload),
                            5,
                        )

    def test_transpose_reserved_bits_are_rejected(self) -> None:
        for payload in (1 << 4, 1 << 5, 3 << 4):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"reserved bits \[5:4\]",
                ):
                    validate_command_encoding(
                        make_command(8, 1, payload),
                        6,
                    )

    def test_matrix_reserved_bits_are_rejected(self) -> None:
        for opcode in (12, 14, 15, 33, 34):
            with self.subTest(opcode=opcode):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"reserved bit \[7\]",
                ):
                    validate_command_encoding(
                        make_command(opcode, 1, 1 << 7),
                        7,
                    )

    def test_local_matrix_opcodes_use_matrix_engine(self) -> None:
        self.assertEqual(engine_for_opcode(33), "matrix")
        self.assertEqual(engine_for_opcode(34), "matrix")

    def test_bmm_reserved_bit_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"reserved bit \[13\]",
        ):
            validate_command_encoding(
                make_command(13, 1, 1 << 13),
                8,
            )

    def test_output_decoder_accepts_supported_types(self) -> None:
        self.assertEqual(dtype_signed_values(b"\x80\x7f", "int8"), [-128, 127])
        self.assertEqual(dtype_signed_values(b"\x00\x80", "int16"), [-32768])
        self.assertEqual(
            dtype_signed_values(b"\x00\x00\x00\x80", "int32"),
            [-2147483648],
        )

    def test_output_decoder_rejects_unknown_type(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "unsupported dtype"):
            dtype_signed_values(b"\x00", "int2")


if __name__ == "__main__":
    unittest.main()
