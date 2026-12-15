from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "npu_assembler", ROOT / "traditional" / "npu_assembler.py"
)
assert SPEC is not None and SPEC.loader is not None
npu_assembler = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = npu_assembler
SPEC.loader.exec_module(npu_assembler)


class CommandTests(unittest.TestCase):
    def test_dtype_codes_assign_packed_int4_to_zero(self) -> None:
        self.assertEqual(
            npu_assembler.DTYPE_CODES,
            {"int4": 0, "int8": 1, "int32": 2, "int16": 3},
        )

    def test_exact_cmd128_encoding(self) -> None:
        payload = 0xABCD_0123456789ABCDEF
        encoded = npu_assembler.encode_command128(
            payload=payload,
            command_id=0x345,
            opcode=27,
            dtype=3,
            flags=0xB,
            timeout_class=2,
            wait0=0x23,
            wait1=0x56,
            signal=0x89,
        )
        low, high = struct.unpack("<QQ", encoded)
        self.assertEqual(low, 0x0123456789ABCDEF)
        self.assertEqual(
            high,
            0xABCD
            | (3 << 16)
            | (2 << 18)
            | (0xB << 20)
            | (0x89 << 24)
            | (0x56 << 32)
            | (0x23 << 40)
            | (0x345 << 48)
            | (27 << 58),
        )

    def test_event_generation_and_command_ranges_are_rejected(self) -> None:
        with self.assertRaisesRegex(npu_assembler.CompileError, "generation 0"):
            npu_assembler.encode_command128(
                0,
                1,
                0,
                1,
                0,
                0,
                {"id": 3, "generation": 1},
                "none",
                "none",
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "0..1023"):
            npu_assembler.encode_command128(
                0, 1024, 0, 1, 0, 0, "none", "none", "none"
            )
        self.assertEqual(
            len(
                npu_assembler.encode_command128(
                    0, 1, 42, 1, 0, 0, "none", "none", "none"
                )
            ),
            16,
        )
        self.assertEqual(
            len(npu_assembler.encode_command128(
                0, 1, 49, 1, 0, 0, "none", "none", "none"
            )),
            16,
        )
        self.assertEqual(
            len(npu_assembler.encode_command128(
                0, 1, 56, 1, 0, 0, "none", "none", "none"
            )),
            16,
        )
        self.assertEqual(
            len(npu_assembler.encode_command128(
                0, 1, 0, 0, 0, 0, "none", "none", "none"
            )),
            16,
        )


class AssemblerTests(unittest.TestCase):
    @staticmethod
    def example(name: str) -> dict:
        return json.loads(
            (ROOT / "examples" / name).read_text(encoding="utf-8")
        )

    def test_example_int8_fields_are_at_exact_bit_positions(self) -> None:
        operations, commands = npu_assembler.compile_document(
            self.example("int8_regression.json")
        )
        self.assertEqual(len(operations), 2)
        self.assertEqual(len(commands), 32)
        dma = operations[0]
        expected_dma = (
            (0x08200000 << 52)
            | (0x00001000 << 24)
            | (64 << 4)
            | (1 << 2)
        )
        self.assertEqual(dma.opcode, 5)
        self.assertEqual(dma.payload, expected_dma)
        self.assertEqual(dma.signal_event, 0)
        matrix = operations[1]
        expected_matrix = (
            (0x40 << 66)
            | (0x80 << 52)
            | (0xC0 << 38)
            | (7 << 20)
            | (7 << 14)
            | (7 << 8)
            | (1 << 5)
        )
        self.assertEqual(matrix.opcode, 12)
        self.assertEqual(matrix.payload, expected_matrix)
        self.assertEqual(matrix.wait_events, (0, npu_assembler.EVENT_NONE))
        _low, high = struct.unpack("<QQ", matrix.command)
        self.assertEqual((high >> 16) & 0x3, 1)
        self.assertEqual((high >> 58) & 0x3F, 12)
        self.assertEqual((high >> 63) & 0x1, 0)

    def test_example_int16_header_and_matrix_dtype_fields(self) -> None:
        operations, commands = npu_assembler.compile_document(
            self.example("int16_regression.json")
        )
        self.assertEqual(len(commands), 32)
        for operation in operations:
            _low, high = struct.unpack("<QQ", operation.command)
            self.assertEqual((high >> 16) & 0x3, 3)
        matrix = operations[1]
        self.assertEqual((matrix.payload >> 5) & 0x3, 3)
        self.assertEqual(matrix.payload & 0x1F, 0)

    def test_direct_gemm_encodes_panel_references_and_shape(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"axi_addr_bits": 40},
            "tensors": {
                "a_panel": {"addr": 0x40, "space": "l1", "dtype": "int8"},
                "b_panel": {"addr": 0x80, "space": "l1", "dtype": "int8"},
                "c_panel": {"addr": 0xC0, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "direct",
                    "engine": "matrix",
                    "opcode": "DIRECT_GEMM",
                    "fields": {
                        "common": {
                            "src0": "a_panel",
                            "src1": "b_panel",
                            "dst": "c_panel",
                        },
                        "matrix": {
                            "m": 16,
                            "n": 16,
                            "k": 16384,
                            "accumulate_c": True,
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        self.assertEqual(operation.opcode, 35)
        self.assertEqual(
            operation.payload,
            (0x01 << 66)
            | (0x02 << 52)
            | (0x03 << 38)
            | (15 << 32)
            | (15 << 26)
            | (16383 << 12)
            | 1,
        )
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual((high >> 58) & 0x3F, 35)

    def test_direct_gemm_rejects_oversized_tiles_and_requantization(self) -> None:
        tensors = {
            "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x80, "space": "l1", "dtype": "int8"},
            "c": {"addr": 0xC0, "space": "l1", "dtype": "int32"},
        }
        common = {"src0": "a", "src1": "b", "dst": "c"}
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..16"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM", common, {"m": 17, "n": 16, "k": 1},
                tensors, "direct"
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "shift 0"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                common,
                {"m": 16, "n": 16, "k": 1, "requant_shift": 1},
                tensors,
                "direct",
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..16384"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                common,
                {"m": 16, "n": 16, "k": 16385},
                tensors,
                "direct",
            )

    def test_direct_gemm_encodes_matrix_requant_profile(self) -> None:
        tensors = {
            "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x80, "space": "l1", "dtype": "int4"},
            "c": {"addr": 0xC0, "space": "l1", "dtype": "int8"},
        }
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {
                "m": 1,
                "n": 16,
                "k": 128,
                "compact_a": True,
                "compact_c": True,
                "requant_profile": 7,
            },
            tensors,
            "awq_w4a8",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 3) & 1, 1)
        self.assertEqual((payload >> 6) & 0x3F, 7)
        high_payload, _ = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {"m": 1, "n": 16, "k": 128, "requant_profile": 777},
            tensors,
            "high_profile",
        )
        self.assertEqual((high_payload >> 36) & 0x3, 3)
        self.assertEqual((high_payload >> 30) & 0x3, 0)
        self.assertEqual((high_payload >> 6) & 0x3F, 9)
        with self.assertRaisesRegex(npu_assembler.CompileError, "0..1023"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {"m": 1, "n": 16, "k": 128, "requant_profile": 1024},
                tensors,
                "bad_profile",
            )

    def test_direct_gemm_encodes_grouped_awq_requant(self) -> None:
        tensors = {
            "a": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x3000, "space": "l1", "dtype": "int4"},
            "c": {"addr": 0x50000, "space": "l1", "dtype": "int32"},
        }
        common = {"src0": "a", "src1": "b", "dst": "c"}
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            common,
            {
                "m": 1,
                "n": 16,
                "k": 1280,
                "compact_a": True,
                "compact_c": True,
                "requant_profile": 1,
                "awq_grouped_requant": True,
                "accumulate_c": True,
            },
            tensors,
            "awq_grouped",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 4) & 1, 1)
        self.assertEqual((payload >> 6) & 0x3F, 1)
        self.assertEqual((payload >> 12) & 0x3FFF, 1279)
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "2..38 complete K=128"
        ):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                common,
                {
                    "m": 1,
                    "n": 16,
                    "k": 129,
                    "compact_a": True,
                    "compact_c": True,
                    "requant_profile": 1,
                    "awq_grouped_requant": True,
                },
                tensors,
                "bad_awq_grouped",
            )
    def test_direct_gemm_encodes_w4a8_from_operand_dtypes(self) -> None:
        tensors = {
            "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x80, "space": "l1", "dtype": "int4"},
            "c": {"addr": 0xC0, "space": "l1", "dtype": "int32"},
        }
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {
                "m": 1,
                "n": 16,
                "k": 4864,
                "compact_a": True,
                "compact_c": True,
                "b_int4": True,
            },
            tensors,
            "w4a8",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 3) & 1, 1)
        self.assertEqual((payload >> 12) & 0x3FFF, 4863)
        block_payload, _ = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {
                "m": 1,
                "n": 16,
                "k": 65,
                "compact_a": True,
                "compact_c": True,
                "q4_block_partials": True,
            },
            tensors,
            "w4a8_blocks",
        )
        self.assertEqual((block_payload >> 4) & 1, 1)
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "requires W4A8"
        ):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {
                    "m": 1,
                    "n": 16,
                    "k": 65,
                    "compact_c": False,
                    "q4_block_partials": True,
                },
                tensors,
                "w4a8_blocks",
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..4864"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {"m": 1, "n": 16, "k": 4865},
                tensors,
                "w4a8",
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "must agree"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {"m": 1, "n": 16, "k": 8, "b_int4": False},
                tensors,
                "w4a8",
            )

    def test_direct_gemm_encodes_native_q6_w6a8_partials(self) -> None:
        tensors = {
            "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x80, "space": "l1", "dtype": "int8"},
            "c": {"addr": 0xC0, "space": "l1", "dtype": "int32"},
        }
        common = {"src0": "a", "src1": "b", "dst": "c"}
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            common,
            {
                "m": 1,
                "n": 16,
                "k": 2048,
                "compact_a": True,
                "compact_c": True,
                "b_q6": True,
            },
            tensors,
            "w6a8",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 5) & 1, 1)
        self.assertEqual((payload >> 4) & 1, 0)
        self.assertEqual((payload >> 3) & 1, 0)
        self.assertEqual((payload >> 2) & 1, 1)
        self.assertEqual((payload >> 12) & 0x3FFF, 2047)

        for bad_fields, message in (
            ({"m": 2, "compact_c": True}, "M=1"),
            ({"m": 1, "compact_c": False}, "M=1"),
            ({"m": 1, "compact_c": True, "accumulate_c": True}, "M=1"),
            ({"m": 1, "compact_c": True, "q4_block_partials": True}, "M=1"),
        ):
            with self.assertRaisesRegex(npu_assembler.CompileError, message):
                npu_assembler.encode_matrix_payload(
                    "DIRECT_GEMM",
                    common,
                    {
                        "n": 16,
                        "k": 64,
                        "b_q6": True,
                        **bad_fields,
                    },
                    tensors,
                    "w6a8",
                )
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..2048"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                common,
                {
                    "m": 1,
                    "n": 16,
                    "k": 2049,
                    "compact_c": True,
                    "b_q6": True,
                },
                tensors,
                "w6a8",
            )

    def test_direct_gemm_encodes_reconfigurable_m1_shape(self) -> None:
        tensors = {
            "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
            "b": {"addr": 0x80, "space": "l1", "dtype": "int4"},
            "c": {"addr": 0xC0, "space": "l1", "dtype": "int32"},
        }
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {
                "m": 1,
                "n": 16,
                "k": 496,
                "compact_a": True,
                "compact_c": True,
                "b_int4": True,
            },
            tensors,
            "direct",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 32) & 0x3F, 0)
        self.assertEqual((payload >> 26) & 0x3F, 15)
        self.assertEqual((payload >> 12) & 0x3FFF, 495)
        self.assertEqual((payload >> 1) & 0x1, 1)
        self.assertEqual((payload >> 2) & 0x1, 1)
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "M=1 Direct topology"
        ):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {"m": 2, "n": 16, "k": 16, "compact_c": True},
                tensors,
                "direct",
            )
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..4864"):
            npu_assembler.encode_matrix_payload(
                "DIRECT_GEMM",
                {"src0": "a", "src1": "b", "dst": "c"},
                {"m": 1, "n": 16, "k": 4865},
                tensors,
                "direct",
            )
        tail_payload, _ = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            {"m": 1, "n": 16, "k": 17, "compact_a": True},
            tensors,
            "direct",
        )
        self.assertEqual((tail_payload >> 1) & 0x1, 1)
    def test_l1_aref_accepts_2048_kib_and_rejects_the_next_byte(self) -> None:
        target = {"axi_addr_bits": 40}
        self.assertEqual(
            npu_assembler.encode_aref(
                {"addr": 0x1FFFFF, "space": "l1", "dtype": "int8"},
                target,
                "tensor",
            ),
            0x1FFFFF,
        )
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "byte address within 2048 KiB"
        ):
            npu_assembler.encode_aref(
                {"addr": 0x200000, "space": "l1", "dtype": "int8"},
                target,
                "tensor",
            )

    def test_relocatable_ddr_aref_requires_nonzero_selector(self) -> None:
        target = {
            "axi_addr_bits": 40,
            "relocatable_gaddr": True,
        }
        encoded = npu_assembler.encode_aref(
            {
                "addr": 0x345678,
                "space": "ddr",
                "base_select": "output",
                "dtype": "int8",
                "region_bytes": 16,
            },
            target,
            "tensor",
        )
        self.assertEqual(encoded, 0x0C345678)
        for reference in (
            {
                "addr": 0,
                "space": "ddr",
                "dtype": "int8",
            },
            {
                "addr": 0,
                "space": "ddr",
                "base_select": 0,
                "dtype": "int8",
            },
        ):
            with self.assertRaisesRegex(
                npu_assembler.CompileError,
                "selector",
            ):
                npu_assembler.encode_aref(
                    reference, target, "tensor"
                )
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "24-bit"
        ):
            npu_assembler.encode_aref(
                {
                    "addr": 1 << 24,
                    "space": "ddr",
                    "base_select": "input",
                    "dtype": "int8",
                },
                target,
                "tensor",
            )

    def test_removed_dma_bit_fields_are_rejected(self) -> None:
        tensors = {
            "src": {"addr": 0x100, "space": "l1", "dtype": "int8"},
            "dst": {"addr": 0x200, "space": "l1", "dtype": "int8"},
        }
        common = {"src0": "src", "dst": "dst"}
        target = {"axi_addr_bits": 40}
        for opcode, base_fields in (
            ("COPY_1D", {"shape": [4], "count": 4}),
            ("TRANSPOSE_2D", {"shape": [2, 2]}),
        ):
            for field in ("src_nibble", "dst_nibble"):
                for value in (0, 1):
                    with self.subTest(
                        opcode=opcode, field=field, value=value
                    ):
                        fields = dict(base_fields)
                        fields[field] = value
                        with self.assertRaisesRegex(
                            npu_assembler.CompileError, "not supported"
                        ):
                            npu_assembler.encode_dma_payload(
                                opcode,
                                common,
                                fields,
                                tensors,
                                target,
                                opcode.lower(),
                            )

    def test_transpose_optional_strided_source_rows(self) -> None:
        tensors = {
            "src": {"addr": 0x100, "space": "l1", "dtype": "int16"},
            "dst": {"addr": 0x200, "space": "l1", "dtype": "int16"},
        }
        payload, _dtype = npu_assembler.encode_dma_payload(
            "TRANSPOSE_2D",
            {"src0": "src", "dst": "dst"},
            {"shape": [16, 64], "src_stride_bytes": 512},
            tensors,
            {"axi_addr_bits": 40},
            "transpose.strided",
        )
        self.assertEqual((payload & 0x3F) * 16, 512)

        for stride in (127, 64, 1024):
            with self.subTest(stride=stride):
                with self.assertRaises(npu_assembler.CompileError):
                    npu_assembler.encode_dma_payload(
                        "TRANSPOSE_2D",
                        {"src0": "src", "dst": "dst"},
                        {"shape": [16, 64], "src_stride_bytes": stride},
                        tensors,
                        {"axi_addr_bits": 40},
                        "transpose.invalid_stride",
                    )

    def test_pack_uses_wide_stride_block_fields(self) -> None:
        tensors = {
            "src": {"addr": 0x100, "space": "l1", "dtype": "int8"},
            "dst": {"addr": 0x200, "space": "l1", "dtype": "int8"},
        }
        common = {"src0": "src", "dst": "dst"}
        target = {"axi_addr_bits": 40}
        payload, _dtype = npu_assembler.encode_dma_payload(
            "PACK",
            common,
            {
                "segment_count": 64,
                "segment_bytes": 64,
                "segment_stride": 4096,
            },
            tensors,
            target,
            "pack",
        )
        self.assertEqual(
            payload & ((1 << 24) - 1),
            (63 << 18) | (63 << 12) | 4095,
        )
        for field, value in (
            ("segment_count", 65),
            ("segment_bytes", 257),
            ("segment_stride", 4097),
        ):
            fields = {
                "segment_count": 1,
                "segment_bytes": 1,
                "segment_stride": 1,
            }
            fields[field] = value
            with self.subTest(field=field):
                with self.assertRaises(npu_assembler.CompileError):
                    npu_assembler.encode_dma_payload(
                        "PACK",
                        {
                            "src0": {
                                "addr": 0x100,
                                "space": "l1",
                                "dtype": "int32",
                            },
                            "dst": {
                                "addr": 0x200,
                                "space": "l1",
                                "dtype": "int32",
                            },
                        }
                        if field == "segment_bytes"
                        else common,
                        fields,
                        tensors,
                        target,
                        "pack",
                    )

    def test_control_event_rearm_uses_signal_field(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "produce",
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 17,
                    "fields": {"control": {}},
                },
                {
                    "name": "rearm",
                    "engine": "control",
                    "opcode": "EVENT_REARM",
                    "signal_event": 17,
                    "fields": {"control": {}},
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[1].command)
        self.assertEqual((high >> 24) & 0xFF, 17)
        self.assertEqual((high >> 32) & 0xFFFF, 0xFFFF)
        document["operations"][1]["wait_events"] = [3]
        with self.assertRaisesRegex(npu_assembler.CompileError, "has no waits"):
            npu_assembler.compile_document(document)

    def test_control_event_rearm_range_recycles_dense_pool(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                *[
                    {
                        "name": f"produce_{event}",
                        "engine": "control",
                        "opcode": "EVENT_SIGNAL",
                        "signal_event": event,
                        "fields": {"control": {}},
                    }
                    for event in range(4)
                ],
                {
                    "name": "rearm_range",
                    "engine": "control",
                    "opcode": "EVENT_REARM_RANGE",
                    "signal_event": 3,
                    "fields": {"control": {}},
                },
                {
                    "name": "reuse_0",
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 0,
                    "fields": {"control": {}},
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[4].command)
        self.assertEqual(low, 0)
        self.assertEqual((high >> 58) & 0x3F, 52)
        self.assertEqual((high >> 24) & 0xFF, 3)
        del document["operations"][1]
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "earlier producer of event ID 1"
        ):
            npu_assembler.compile_document(document)

    def test_control_weight_window_encodes_ordered_static_switch(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "weights_11",
                    "engine": "control",
                    "opcode": "SET_WEIGHT_WINDOW",
                    "fields": {"control": {"weight_window": 11}},
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual(low, 0)
        self.assertEqual((high >> 12) & 0xF, 11)
        self.assertEqual((high >> 58) & 0x3F, 44)
        document["operations"][0]["wait_events"] = [3]
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "cannot carry wait or signal"
        ):
            npu_assembler.compile_document(document)

    def test_control_kv_window_encodes_ordered_static_switch(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "kv_7",
                    "engine": "control",
                    "opcode": "SET_KV_WINDOW",
                    "fields": {"control": {"kv_window": 0xA7}},
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual(low, 0)
        self.assertEqual((high >> 8) & 0xFF, 0xA7)
        self.assertEqual((high >> 58) & 0x3F, 46)
        document["operations"][0]["signal_event"] = 3
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "cannot carry wait or signal"
        ):
            npu_assembler.compile_document(document)

    def test_context_guard_encodes_program_sequencer_predicate(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "skip_inactive_attention_tile",
                    "engine": "control",
                    "opcode": "CONTEXT_GUARD",
                    "fields": {
                        "control": {
                            "predicate": "valid_tokens_le",
                            "compare_value": 255,
                            "skip_commands": 317,
                        }
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 58) & 0x3F, 53)
        self.assertEqual((high >> 14) & 0x3, 0)
        self.assertEqual((low >> 48) & 0xFFFF, 317)
        self.assertEqual(low & 0xFFFFFFFF, 255)
        document["operations"][0]["signal_event"] = 1
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "cannot carry wait or signal"
        ):
            npu_assembler.compile_document(document)

        document["operations"][0].pop("signal_event")
        document["operations"][0]["fields"]["control"]["skip_commands"] = 0
        with self.assertRaisesRegex(npu_assembler.CompileError, "outside 1..65535"):
            npu_assembler.compile_document(document)

    def test_context_patch_encodes_aref_relocation_metadata(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "patch_kv_read",
                    "engine": "control",
                    "opcode": "CONTEXT_PATCH",
                    "fields": {"control": {
                        "target": "src0_aref", "stride_bytes": 512,
                        "wrap_log2": 15, "position_bias": -128,
                    }},
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 58) & 0x3F, 53)
        self.assertEqual((high >> 16) & 0xFF, 0x02)
        self.assertEqual((low >> 48) & 0xFFFF, 512)
        self.assertEqual((low >> 32) & 0xFF, 15)
        bias_raw = ((low >> 40) & 0xFF) | (((high >> 2) & 0x3FFF) << 8)
        self.assertEqual(bias_raw, (1 << 22) - 128)
        self.assertEqual(low & 0xFFFFFF, 0xC025A7)
        self.assertEqual(high & 0x3, 0)
        # Sequencer metadata cannot carry the normal ordered flag or a
        # command/event header.  The compiler may keep the flag in its
        # scheduling document, but the emitted wire record must remain a
        # pure CONTEXT_PATCH marker with zero command-id/wait fields.
        document["operations"][0]["flags"] = {"ordered": True}
        operations, _commands = npu_assembler.compile_document(document)
        _low, ordered_high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((ordered_high >> 16) & 0xFF, 0x02)
        self.assertEqual((ordered_high >> 24) & 0xFFFFFF, 0)
        document["operations"][0]["fields"]["control"].update({
            "target": "online_valid_length",
            "stride_bytes": 0,
            "wrap_log2": 0,
            "position_bias": -128,
        })
        operations, _commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 0xFF, 0x02)
        self.assertEqual((high >> 58) & 0x3F, 53)
        self.assertEqual(high & 0x3, 2)
        self.assertEqual((low >> 48) & 0xFFFF, 0)
        document["operations"][0]["fields"]["control"]["target"] = "bad"
        with self.assertRaisesRegex(
            npu_assembler.CompileError,
            "use src0_aref, dst_aref, or online_valid_length",
        ):
            npu_assembler.compile_document(document)

    def test_event_id_reuse_requires_rearm(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "first",
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 7,
                    "fields": {"control": {}},
                },
                {
                    "name": "rearm",
                    "engine": "control",
                    "opcode": "EVENT_REARM",
                    "signal_event": 7,
                    "fields": {"control": {}},
                },
                {
                    "name": "second",
                    "engine": "control",
                    "opcode": "EVENT_SIGNAL",
                    "signal_event": 7,
                    "fields": {"control": {}},
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(
            [operation.signal_event for operation in operations],
            [7, 7, 7],
        )
        del document["operations"][1]
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "needs EVENT_REARM"
        ):
            npu_assembler.compile_document(document)

    def test_matrix_direct_shift_bias_and_reserved_fields(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "a": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "b": {"addr": 0x2000, "space": "l1", "dtype": "int8"},
                "c": {"addr": 0x3000, "space": "l1", "dtype": "int8"},
                "bias": {
                    "addr": 0x4000,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "gemm",
                    "engine": "matrix",
                    "opcode": "GEMM",
                    "fields": {
                        "common": {
                            "src0": "a",
                            "src1": "b",
                            "dst": "c",
                            "aux0": "bias",
                        },
                        "matrix": {
                            "m": 2,
                            "n": 3,
                            "k": 4,
                            "bias_enable": True,
                            "requant_shift": 31,
                        },
                    },
                },
                {
                    "name": "bmm",
                    "engine": "matrix",
                    "opcode": "BMM",
                    "fields": {
                        "common": {
                            "src0": "a",
                            "src1": "b",
                            "dst": "c",
                        },
                        "matrix": {
                            "batch_count": 5,
                            "m": 6,
                            "n": 7,
                            "k": 8,
                            "requant_shift": 5,
                        },
                    },
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        gemm = operations[0].payload
        self.assertEqual((gemm >> 26) & 0xFFF, 0x100)
        self.assertEqual((gemm >> 20) & 0x3F, 1)
        self.assertEqual((gemm >> 14) & 0x3F, 2)
        self.assertEqual((gemm >> 8) & 0x3F, 3)
        self.assertEqual((gemm >> 7) & 0x1, 0)
        self.assertEqual((gemm >> 5) & 0x3, 1)
        self.assertEqual(gemm & 0x1F, 31)
        bmm = operations[1].payload
        self.assertEqual((bmm >> 32) & 0x3F, 4)
        self.assertEqual((bmm >> 26) & 0x3F, 5)
        self.assertEqual((bmm >> 20) & 0x3F, 6)
        self.assertEqual((bmm >> 14) & 0x3F, 7)
        self.assertEqual((bmm >> 13) & 0x1, 0)
        self.assertEqual((bmm >> 11) & 0x3, 1)
        self.assertEqual((bmm >> 6) & 0x1F, 5)
        self.assertEqual(bmm & 0x3F, 0)

        document["operations"][0]["fields"]["matrix"]["b_int4"] = True
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "not supported"
        ):
            npu_assembler.compile_document(document)

        del document["operations"][0]["fields"]["matrix"]["b_int4"]
        document["tensors"]["b"]["dtype"] = "int4"
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "same dtype"
        ):
            npu_assembler.compile_document(document)

    def test_matrix_local_partial_sum_opcodes(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "a": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "b": {"addr": 0x2000, "space": "l1", "dtype": "int8"},
                "c": {"addr": 0x3000, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "local_zero",
                    "engine": "matrix",
                    "opcode": "GEMM_ZERO_LOCAL",
                    "fields": {
                        "common": {"dst": "c"},
                        "matrix": {
                            "m": 4,
                            "n": 16,
                            "k": 1,
                        },
                    },
                },
                {
                    "name": "hold",
                    "engine": "matrix",
                    "opcode": "GEMM_ACCUM_HOLD",
                    "fields": {
                        "common": {
                            "src0": "a",
                            "src1": "b",
                            "dst": "c",
                        },
                        "matrix": {
                            "m": 4,
                            "n": 16,
                            "k": 64,
                        },
                    },
                },
            ],
        }
        operations, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), 32)
        self.assertEqual(
            [operation.opcode for operation in operations],
            [33, 34],
        )
        self.assertEqual(
            [operation.engine_opcode for operation in operations],
            [
                npu_assembler.OPCODES["matrix"]["GEMM_ZERO_LOCAL"],
                npu_assembler.OPCODES["matrix"]["GEMM_ACCUM_HOLD"],
            ],
        )

    def test_vector_and_complex_payloads(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "a": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "b": {"addr": 0x1100, "space": "l1", "dtype": "int8"},
                "c": {"addr": 0x1200, "space": "l1", "dtype": "int8"},
                "d": {"addr": 0x1300, "space": "l1", "dtype": "int8"},
            },
            "operations": [
                {
                    "name": "add",
                    "engine": "vector",
                    "opcode": "ADD",
                    "fields": {
                        "common": {"src0": "a", "src1": "b", "dst": "c"},
                        "vector": {
                            "rows": 3,
                            "length": 7,
                            "broadcast1": "feature",
                        },
                    },
                },
                {
                    "name": "gelu",
                    "engine": "complex",
                    "opcode": "ACT",
                    "fields": {
                        "common": {"src0": "c", "dst": "d"},
                        "complex": {
                            "rows": 3,
                            "length": 7,
                            "function": "gelu",
                            "src0_scale": 0.25,
                            "dst_scale": 0.125,
                            "input_clip_min": -8.0,
                            "input_clip_max": 8.0,
                        },
                    },
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        vector = operations[0].payload
        self.assertEqual((vector >> 64) & 0xFFFF, 0x100)
        self.assertEqual((vector >> 48) & 0xFFFF, 0x110)
        self.assertEqual((vector >> 16) & 0xFFFF, 0x120)
        self.assertEqual((vector >> 11) & 0x1F, 2)
        self.assertEqual((vector >> 6) & 0x1F, 6)
        self.assertEqual((vector >> 2) & 0x3, 3)
        self.assertEqual(vector & 0x3, 0)
        complex_payload = operations[1].payload
        meta = complex_payload & ((1 << 19) - 1)
        self.assertEqual((meta >> 17) & 0x3, 2)
        self.assertEqual((meta >> 13) & 0xF, 0xE)
        self.assertEqual((meta >> 9) & 0xF, 0xD)
        self.assertEqual((meta >> 5) & 0x3, 1)

        document["operations"][0]["fields"]["common"][
            "saturate_enable"
        ] = False
        document["operations"][0]["fields"]["vector"][
            "overflow_mode"
        ] = "wrap"
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(operations[0].payload & 0x3, 2)

        document["operations"][0]["fields"]["vector"][
            "overflow_mode"
        ] = "error"
        with self.assertRaisesRegex(
            npu_assembler.CompileError,
            "overflow_mode.*use saturate, wrap",
        ):
            npu_assembler.compile_document(document)

    def test_fp_add_selects_fp32_or_fp16_and_zero_metadata(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "a": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "b": {"addr": 0x2400, "space": "l1", "dtype": "int32"},
                "c": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "fp32_add",
                    "engine": "complex",
                    "opcode": "FP32_ADD",
                    "fields": {
                        "common": {"src0": "a", "src1": "b", "dst": "c"},
                        "complex": {"rows": 3, "length": 255},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        payload = operation.payload
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x89)
        self.assertEqual((high >> 58) & 0x3F, 38)
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual((payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((payload >> 48) & 0xFFFF, 0x240)
        self.assertEqual((payload >> 32) & 0xFFFF, 0x280)
        self.assertEqual((payload >> 27) & 0x1F, 2)
        self.assertEqual((payload >> 19) & 0xFF, 254)
        self.assertEqual(payload & 0x7FFFF, 0)

        for tensor in document["tensors"].values():
            tensor["dtype"] = "int16"
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 0x3, 3)

        document["tensors"]["b"]["dtype"] = "int32"
        with self.assertRaisesRegex(npu_assembler.CompileError, "match src0"):
            npu_assembler.compile_document(document)

    def test_fp32_sum_encodes_reduction_slice_role(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "sum": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "fp32_sum",
                    "engine": "complex",
                    "opcode": "FP32_SUM",
                    "fields": {
                        "common": {"src0": "x", "dst": "sum"},
                        "complex": {
                            "rows": 1,
                            "length": 256,
                            "slice_role": "reduce0_partial",
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x8A)
        self.assertEqual((high >> 58) & 0x3F, 39)
        self.assertEqual((operation.payload >> 48) & 0xFFFF, 0)
        self.assertEqual((operation.payload >> 14) & 0x7, 1)

        document["operations"][0]["fields"]["complex"]["rows"] = 2
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "sliced Complex.*rows=1"
        ):
            npu_assembler.compile_document(document)

        document["operations"][0]["fields"]["complex"] = {
            "rows": 1,
            "length": 256,
        }
        document["tensors"]["x"]["dtype"] = "int16"
        document["tensors"]["sum"]["dtype"] = "int16"
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 0x3, 3)

        document["tensors"]["sum"]["dtype"] = "int32"
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual((operations[0].payload >> 13) & 1, 1)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 3, 3)  # FP16 input determines the command header.
        self.assertEqual((operations[0].payload >> 14) & 7, 0)

        document["tensors"]["x"]["dtype"] = "int32"
        document["tensors"]["sum"]["dtype"] = "int16"
        with self.assertRaisesRegex(npu_assembler.CompileError, "wide reduction"):
            npu_assembler.compile_document(document)

    def test_mixed_fma_encodes_fp16_and_fp32_modes(self) -> None:
        for dtype, dtype_code in (("int16", 3), ("int32", 2)):
            document = {
                "schema_version": 1,
                "target": {"command_format": npu_assembler.COMMAND_FORMAT},
                "tensors": {
                    "a": {"addr": 0x2000, "space": "l1", "dtype": dtype},
                    "b": {"addr": 0x2400, "space": "l1", "dtype": dtype},
                    "c": {"addr": 0x2800, "space": "l1", "dtype": dtype},
                },
                "operations": [{
                    "name": f"mixed_fma_{dtype}",
                    "engine": "complex",
                    "opcode": "MIXED_FMA",
                    "fields": {
                        "common": {"src0": "a", "src1": "b", "dst": "c"},
                        "complex": {"rows": 3, "length": 255},
                    },
                }],
            }
            operations, _commands = npu_assembler.compile_document(document)
            operation = operations[0]
            _low, high = struct.unpack("<QQ", operation.command)
            self.assertEqual(operation.engine_opcode, 0x8F)
            self.assertEqual((high >> 58) & 0x3F, 47)
            self.assertEqual((high >> 16) & 0x3, dtype_code)
            self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
            self.assertEqual((operation.payload >> 48) & 0xFFFF, 0x240)
            self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x280)
            self.assertEqual(operation.payload & 0x7FFFF, 0)

            document["operations"][0]["fields"]["complex"].update({
                "input_fixed": True,
                "output_fixed": True,
                "input_fraction_bits": 4,
                "output_fraction_bits": 7,
            })
            operations, _commands = npu_assembler.compile_document(document)
            self.assertEqual(operations[0].payload & 0x7FFFF,
                             3 | (4 << 2) | (7 << 7))

    def test_fp32_mac_encodes_int32_source_mode(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "matrix_acc": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "scale": {"addr": 0x2400, "space": "l1", "dtype": "int32"},
                "acc": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "fp32_mac",
                    "engine": "complex",
                    "opcode": "FP32_MAC",
                    "fields": {
                        "common": {
                            "src0": "matrix_acc",
                            "src1": "scale",
                            "dst": "acc",
                        },
                        "complex": {
                            "rows": 3,
                            "length": 255,
                            "src0_i32": True,
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x8B)
        self.assertEqual((high >> 58) & 0x3F, 40)
        self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((operation.payload >> 48) & 0xFFFF, 0x240)
        self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x280)
        self.assertEqual(operation.payload & 0x7FFFF, 1)

        document["tensors"]["row_scale"] = {
            "addr": 0x2c00, "space": "l1", "dtype": "int32"
        }
        common = document["operations"][0]["fields"]["common"]
        common["src2"] = "row_scale"
        document["operations"][0]["fields"]["complex"][
            "src1_broadcast"
        ] = "feature"
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & 0x7FFFF
        self.assertEqual((meta >> 3) & 0xFFFF, 0x2c0)
        self.assertEqual(meta & 0x7, 0x7)

        document["operations"][0]["fields"]["complex"]["src0_i32"] = "yes"
        with self.assertRaisesRegex(npu_assembler.CompileError, "true or false"):
            npu_assembler.compile_document(document)

        document["operations"][0]["fields"]["complex"] = {
            "rows": 3,
            "length": 255,
        }
        common.pop("src2")
        for name in ("matrix_acc", "scale", "acc"):
            document["tensors"][name]["dtype"] = "int16"
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 0x3, 3)

    def test_fp32_requantize_encodes_parameter_record_and_output_dtype(
        self,
    ) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "acc": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "output": {"addr": 0x2400, "space": "l1", "dtype": "int16"},
                "qparams": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "fp32_requantize",
                    "engine": "complex",
                    "opcode": "FP32_REQUANTIZE",
                    "fields": {
                        "common": {
                            "src0": "acc",
                            "dst": "output",
                            "quant_params": "qparams",
                        },
                        "complex": {"rows": 2, "length": 127},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x8C)
        self.assertEqual((high >> 58) & 0x3F, 41)
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x240)
        self.assertEqual((operation.payload >> 27) & 0x1F, 1)
        self.assertEqual((operation.payload >> 19) & 0xFF, 126)
        self.assertEqual((operation.payload >> 3) & 0xFFFF, 0x280)
        self.assertEqual((operation.payload >> 1) & 0x3, 3)
        self.assertEqual(operation.payload & 0x1, 1)

        document["tensors"]["output"]["dtype"] = "int4"
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual((operations[0].payload >> 1) & 0x3, 0)

        document["tensors"]["output"]["dtype"] = "int8"
        document["operations"][0]["fields"]["complex"] = {
            "rows": 1,
            "length": 127,
            "matrix_compact_a": True,
        }
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & 0x7FFFF
        self.assertEqual((meta >> 3) & 1, 1)
        self.assertEqual(((meta >> 3) & 0xFFFF) & ~1, 0x280)

    def test_requantize_encodes_int16_to_packed_int4(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "activation": {
                    "addr": 0x2000,
                    "space": "l1",
                    "dtype": "int16",
                },
                "packed": {"addr": 0x2400, "space": "l1", "dtype": "int4"},
                "qparams": {
                    "addr": 0x2800,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "pack_activation",
                    "engine": "complex",
                    "opcode": "REQUANTIZE",
                    "fields": {
                        "common": {
                            "src0": "activation",
                            "dst": "packed",
                            "quant_params": "qparams",
                        },
                        "complex": {"rows": 2, "length": 5},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x88)
        self.assertEqual((high >> 58) & 0x3F, 37)
        self.assertEqual((high >> 16) & 0x3, 3)
        self.assertEqual((operation.payload >> 1) & 0x3, 0)
        self.assertEqual((operation.payload >> 3) & 0xFFFF, 0x280)

        document["tensors"]["packed"]["dtype"] = "int8"
        document["operations"][0]["fields"]["complex"] = {
            "rows": 1,
            "length": 5,
            "matrix_compact_a": True,
        }
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & 0x7FFFF
        self.assertEqual((meta >> 3) & 1, 1)
        self.assertEqual(((meta >> 3) & 0xFFFF) & ~1, 0x280)

        document["operations"][0]["fields"]["complex"]["rows"] = 2
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "requires rows=1"
        ):
            npu_assembler.compile_document(document)


    def test_online_softmax_pv_encodes_l1_state_and_mode(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "scores": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "values": {"addr": 0x2400, "space": "l1", "dtype": "int32",
                           "row_stride_bytes": 256},
                "state": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [{
                "name": "attention_online_init", "engine": "complex",
                "opcode": "ONLINE_SOFTMAX_PV",
                "fields": {"common": {"src0": "scores", "src1": "values", "dst": "state"},
                           "complex": {"rows": 1, "length": 128,
                                       "online_mode": "init"}},
            }],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x90)
        self.assertEqual((high >> 58) & 0x3F, 49)
        self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((operation.payload >> 48) & 0xFFFF, 0x240)
        self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x280)
        self.assertEqual((operation.payload >> 19) & 0xFF, 127)
        self.assertEqual(operation.payload & 0x7FFFF, 0)
        # Raw FP32 preserves the legacy all-zero full-chunk metadata.  A
        # nonzero low seven-bit value is the physical tail's valid count.
        document["operations"][0]["fields"]["complex"]["length"] = 4
        document["tensors"]["scores"]["row_stride_bytes"] = 16
        document["tensors"]["values"]["row_stride_bytes"] = 256
        document["operations"][0]["fields"]["complex"]["valid_length"] = 3
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(operations[0].payload & 0x7FFFF, 3)
        document["operations"][0]["fields"]["complex"].pop("valid_length")
        document["operations"][0]["fields"]["complex"]["length"] = 128
        document["tensors"]["scores"].pop("row_stride_bytes")
        document["operations"][0]["fields"]["complex"]["online_mode"] = "final"
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual((operations[0].payload >> 17) & 0x3, 2)

    def test_online_softmax_pv_int16_encodes_six_bit_value_exponent(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "scores": {"addr": 0x2000, "space": "l1", "dtype": "int16",
                           "row_stride_bytes": 16},
                "values": {"addr": 0x2400, "space": "l1", "dtype": "int16",
                           "row_stride_bytes": 128},
                "state": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [{
                "name": "attention_online_small_v_scale",
                "engine": "complex",
                "opcode": "ONLINE_SOFTMAX_PV",
                "fields": {
                    "common": {"src0": "scores", "src1": "values", "dst": "state"},
                    "complex": {
                        "rows": 1,
                        "length": 1,
                        "valid_length": 1,
                        "online_mode": "init",
                        "src0_scale": 2.0 ** -4,
                        "src1_scale": 2.0 ** -17,
                    },
                },
            }],
        }
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & 0x7FFFF
        self.assertEqual((meta & 0x7F) + 1, 1)
        self.assertEqual((meta >> 7) & 0xF, 0xC)
        self.assertEqual((meta >> 11) & 0x3F, 0x2F)

    def test_fp32_reduce_mac_encodes_native_q4_block_reduction(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "partials": {"addr": 0x2000, "space": "l1", "dtype": "int32"},
                "scales": {"addr": 0x2400, "space": "l1", "dtype": "int32"},
                "acc": {"addr": 0x2800, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "native_q4_reduce",
                    "engine": "complex",
                    "opcode": "FP32_REDUCE_MAC",
                    "fields": {
                        "common": {
                            "src0": "partials",
                            "src1": "scales",
                            "dst": "acc",
                        },
                        "complex": {"rows": 32, "length": 16},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x8E)
        self.assertEqual((high >> 58) & 0x3F, 43)
        self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((operation.payload >> 48) & 0xFFFF, 0x240)
        self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x280)
        self.assertEqual((operation.payload >> 27) & 0x1F, 31)
        self.assertEqual((operation.payload >> 19) & 0xFF, 15)
        self.assertEqual(operation.payload & 0x7FFFF, 1)

        document["operations"][0]["fields"]["complex"]["src1_broadcast"] = (
            "feature"
        )
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "one scale row per partial row"
        ):
            npu_assembler.compile_document(document)

    def test_argmax_encodes_integer_reduction_slice(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "logits": {"addr": 0x2000, "space": "l1", "dtype": "int8"},
                "token": {"addr": 0x3000, "space": "l1", "dtype": "int32"},
            },
            "operations": [
                {
                    "name": "vocab_argmax",
                    "engine": "complex",
                    "opcode": "ARGMAX",
                    "fields": {
                        "common": {"src0": "logits", "dst": "token"},
                        "complex": {
                            "rows": 1,
                            "length": 256,
                            "slice_role": "reduce0_final",
                            "matrix_tiled_c": True,
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        operation = operations[0]
        _low, high = struct.unpack("<QQ", operation.command)
        self.assertEqual(operation.engine_opcode, 0x8D)
        self.assertEqual((high >> 58) & 0x3F, 42)
        self.assertEqual((high >> 16) & 0x3, 1)
        self.assertEqual((operation.payload >> 64) & 0xFFFF, 0x200)
        self.assertEqual((operation.payload >> 48) & 0xFFFF, 0)
        self.assertEqual((operation.payload >> 32) & 0xFFFF, 0x300)
        self.assertEqual((operation.payload >> 14) & 0x7, 2)
        self.assertEqual((operation.payload >> 13) & 0x1, 0)
        self.assertEqual((operation.payload >> 12) & 0x1, 1)

        document["tensors"]["logits"]["dtype"] = "int16"
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 16) & 3, 3)
        self.assertEqual((operations[0].payload >> 12) & 1, 1)

        document["operations"][0]["fields"]["complex"]["matrix_tiled_c"] = False
        document["tensors"]["logits"]["dtype"] = "int32"
        document["operations"][0]["fields"]["complex"][
            "fp32_input"
        ] = True
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual((operations[0].payload >> 13) & 0x1, 1)

        document["operations"][0]["fields"]["common"]["src1"] = "logits"
        with self.assertRaisesRegex(npu_assembler.CompileError, "exactly src0 and dst"):
            npu_assembler.compile_document(document)

    def test_norm_layout_and_size_limits_are_checked(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int16"},
                "gamma": {"addr": 0x2000, "space": "l1", "dtype": "int16"},
                "beta": {"addr": 0x2040, "space": "l1", "dtype": "int16"},
                "y": {"addr": 0x3000, "space": "l1", "dtype": "int16"},
            },
            "operations": [
                {
                    "name": "norm",
                    "engine": "complex",
                    "opcode": "NORM",
                    "fields": {
                        "common": {
                            "src0": "x",
                            "src1": "gamma",
                            "src2": "beta",
                            "dst": "y",
                        },
                        "complex": {
                            "rows": 2,
                            "length": 16,
                            "function": "layernorm",
                            "epsilon": 1.0e-5,
                            "src0_scale": 1.0,
                            "src1_scale": 1.0,
                            "dst_scale": 1.0,
                        },
            },
        }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual((operations[0].payload >> 48) & 0xFFFF, 0x200)
        document["tensors"]["qparams"] = {
            "addr": 0x2400,
            "space": "l1",
            "dtype": "int32",
        }
        document["operations"][0]["fields"]["common"][
            "quant_params"
        ] = "qparams"
        operations, _commands = npu_assembler.compile_document(document)
        metadata = operations[0].payload & ((1 << 19) - 1)
        self.assertEqual(metadata & 1, 1)
        self.assertEqual((metadata >> 2) & 0xFFFF, 0x240)
        document["operations"][0]["fields"]["common"].pop("quant_params")
        document["tensors"]["beta"]["addr"] = 0x2050
        with self.assertRaisesRegex(npu_assembler.CompileError, "next 64-byte"):
            npu_assembler.compile_document(document)
        document["tensors"]["beta"]["addr"] = 0x2040
        document["tensors"]["beta"]["dtype"] = "int8"
        with self.assertRaisesRegex(npu_assembler.CompileError, "src2.dtype.*match"):
            npu_assembler.compile_document(document)
        document["tensors"]["beta"]["dtype"] = "int16"
        document["tensors"]["beta"]["space"] = "ddr"
        with self.assertRaisesRegex(npu_assembler.CompileError, "must reside in L1"):
            npu_assembler.compile_document(document)
        document["tensors"]["beta"]["space"] = "l1"
        document["operations"][0]["fields"]["complex"]["length"] = 257
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..256"):
            npu_assembler.compile_document(document)

    def test_raw_fp32_rmsnorm_has_an_explicit_container_abi(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int32"},
                "gamma": {"addr": 0x1100, "space": "l1", "dtype": "int32"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int32"},
            },
            "operations": [{
                "name": "raw_rmsnorm",
                "engine": "complex",
                "opcode": "NORM",
                "fields": {
                    "common": {"src0": "x", "src1": "gamma", "dst": "y"},
                    "complex": {
                        "rows": 1,
                        "length": 16,
                        "function": "rmsnorm",
                        "raw_fp32": True,
                        "epsilon": 1.0e-5,
                        "src0_scale": 1.0,
                        "src1_scale": 1.0,
                        "dst_scale": 1.0,
                    },
                },
            }],
        }
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(operations[0].payload & 3, 2)
        self.assertEqual((operations[0].payload >> 4) & 7, 0)

        # In the raw-container ABI, the normally unused destination-scale
        # nibble carries the RMSNorm slice role.  It must not alias a legacy
        # qparam record or a fixed-point scale exponent.
        document["operations"][0]["fields"]["complex"]["slice_role"] = "reduce0_partial"
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(operations[0].payload & 3, 2)
        self.assertEqual((operations[0].payload >> 4) & 7, 1)
        document["operations"][0]["fields"]["complex"]["slice_role"] = "reduce1_partial"
        with self.assertRaisesRegex(npu_assembler.CompileError, "no REDUCE1"):
            npu_assembler.compile_document(document)
        document["operations"][0]["fields"]["complex"]["slice_role"] = "single"

        document["operations"][0]["fields"]["complex"]["raw_fp32"] = False
        with self.assertRaisesRegex(npu_assembler.CompileError, "raw_fp32"):
            npu_assembler.compile_document(document)
        document["operations"][0]["fields"]["complex"]["raw_fp32"] = True
        document["operations"][0]["fields"]["complex"]["dst_scale"] = 0.5
        with self.assertRaisesRegex(npu_assembler.CompileError, "must equal 1.0"):
            npu_assembler.compile_document(document)

    def test_rope_i2f_and_add_rescale_slots_are_preserved(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int16"},
                "aux": {"addr": 0x1100, "space": "l1", "dtype": "int16"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int16"},
            },
            "operations": [
                {
                    "name": "rope",
                    "engine": "complex",
                    "opcode": "ROPE",
                    "fields": {
                        "common": {"src0": "x", "src1": "aux", "dst": "y"},
                        "complex": {
                            "rows": 1,
                            "length": 8,
                        },
                    },
                },
                {
                    "name": "i2f",
                    "engine": "complex",
                    "opcode": "I2F",
                    "fields": {
                        "common": {"src0": "x", "dst": "y"},
                        "complex": {
                            "rows": 1,
                            "length": 8,
                            "fraction_bits": 4,
                        },
                    },
                },
                {
                    "name": "f2i",
                    "engine": "complex",
                    "opcode": "F2I",
                    "fields": {
                        "common": {"src0": "x", "dst": "y"},
                        "complex": {
                            "rows": 1,
                            "length": 8,
                            "fraction_bits": 4,
                        },
                    },
                },
                {
                    "name": "rescale",
                    "engine": "complex",
                    "opcode": "ADD_RESCALE",
                    "fields": {
                        "common": {"src0": "x", "src1": "aux", "dst": "y"},
                        "complex": {
                            "rows": 1,
                            "length": 8,
                            "src0_scale": 1.0,
                            "src1_scale": 1.0,
                            "dst_scale": 1.0,
                        },
                    },
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(
            [operation.opcode for operation in operations],
            [29, 31, 31, 32],
        )
        self.assertEqual(operations[1].payload & 0x3F, 4)
        self.assertEqual(operations[2].payload & 0x3F, 0x24)
        for operation, expected in zip(operations, (29, 31, 31, 32)):
            _low, high = struct.unpack("<QQ", operation.command)
            self.assertEqual((high >> 58) & 0x3F, expected)
        self.assertEqual(operations[0].payload & ((1 << 19) - 1), 0)
        self.assertEqual(operations[1].payload & ((1 << 19) - 1), 4)
        document["operations"][0]["fields"]["complex"]["length"] = 7
        with self.assertRaisesRegex(npu_assembler.CompileError, "must be even"):
            npu_assembler.compile_document(document)

    def test_add_rescale_encodes_integer_parameter_record(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "bias": {"addr": 0x1100, "space": "l1", "dtype": "int8"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int8"},
                "qparams": {
                    "addr": 0x1800,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "qadd",
                    "engine": "complex",
                    "opcode": "ADD_RESCALE",
                    "fields": {
                        "common": {
                            "src0": "x",
                            "src1": "bias",
                            "dst": "y",
                            "quant_params": "qparams",
                        },
                        "complex": {
                            "rows": 2,
                            "length": 8,
                            "src1_broadcast": "feature",
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        payload = operations[0].payload
        meta = payload & ((1 << 19) - 1)
        self.assertEqual((payload >> 64) & 0xFFFF, 0x100)
        self.assertEqual((payload >> 48) & 0xFFFF, 0x110)
        self.assertEqual((payload >> 32) & 0xFFFF, 0x120)
        self.assertEqual(meta >> 3, 0x180)
        self.assertEqual((meta >> 1) & 0x3, 3)
        self.assertEqual(meta & 1, 1)

        document["tensors"]["qparams"]["addr"] = 0x1810
        with self.assertRaisesRegex(npu_assembler.CompileError, "64-byte aligned"):
            npu_assembler.compile_document(document)

        document["tensors"]["qparams"]["addr"] = 0x1800
        document["operations"][0]["opcode"] = "MUL_RESCALE"
        operations, _commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", operations[0].command)
        self.assertEqual((high >> 58) & 0x3F, 36)
        del document["operations"][0]["fields"]["common"]["quant_params"]
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "requires a parameter record"
        ):
            npu_assembler.compile_document(document)

    def test_activation_encodes_quantized_parameter_record(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int8"},
                "qparams": {
                    "addr": 0x1800,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "qsigmoid",
                    "engine": "complex",
                    "opcode": "ACT",
                    "fields": {
                        "common": {
                            "src0": "x",
                            "dst": "y",
                            "quant_params": "qparams",
                        },
                        "complex": {
                            "rows": 2,
                            "length": 8,
                            "function": "sigmoid",
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        payload = operations[0].payload
        meta = payload & ((1 << 19) - 1)
        self.assertEqual((payload >> 64) & 0xFFFF, 0x100)
        self.assertEqual((payload >> 48) & 0xFFFF, 0)
        self.assertEqual((payload >> 32) & 0xFFFF, 0x120)
        self.assertEqual(meta >> 3, 0x180)
        self.assertEqual((meta >> 1) & 0x3, 0)
        self.assertEqual(meta & 1, 1)

        document["tensors"]["qparams"]["addr"] = 0x1810
        with self.assertRaisesRegex(npu_assembler.CompileError, "64-byte aligned"):
            npu_assembler.compile_document(document)

        document["tensors"]["qparams"]["addr"] = 0x1800
        document["operations"][0]["fields"]["complex"]["function"] = (
            "silu_stream"
        )
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & ((1 << 19) - 1)
        self.assertEqual(((meta >> 4) << 1), 0x180)
        self.assertEqual((meta >> 1) & 0x3, 3)
        self.assertEqual((meta >> 3) & 1, 1)
        self.assertEqual(meta & 1, 1)

        del document["operations"][0]["fields"]["common"]["quant_params"]
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "silu_stream requires"
        ):
            npu_assembler.compile_document(document)

    def test_softmax_encodes_quantized_parameter_record(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int8"},
                "qparams": {
                    "addr": 0x1800,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "qsoftmax",
                    "engine": "complex",
                    "opcode": "SOFTMAX",
                    "fields": {
                        "common": {
                            "src0": "x",
                            "dst": "y",
                            "quant_params": "qparams",
                        },
                        "complex": {"rows": 2, "length": 8},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        payload = operations[0].payload
        meta = payload & ((1 << 19) - 1)
        self.assertEqual((payload >> 64) & 0xFFFF, 0x100)
        self.assertEqual((payload >> 48) & 0xFFFF, 0)
        self.assertEqual((payload >> 32) & 0xFFFF, 0x120)
        self.assertEqual(meta >> 3, 0x180)
        self.assertEqual(meta & 0x7, 1)

        document["tensors"]["qparams"]["addr"] = 0x1810
        with self.assertRaisesRegex(npu_assembler.CompileError, "64-byte aligned"):
            npu_assembler.compile_document(document)

    def test_softmax_encodes_explicit_slice_roles(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int8"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int8"},
                "qparams": {
                    "addr": 0x1800,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "operations": [
                {
                    "name": "qsoftmax_reduce_final",
                    "engine": "complex",
                    "opcode": "SOFTMAX",
                    "fields": {
                        "common": {
                            "src0": "x",
                            "dst": "y",
                            "quant_params": "qparams",
                        },
                        "complex": {
                            "rows": 1,
                            "length": 16,
                            "slice_role": "reduce0_final",
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        meta = operations[0].payload & ((1 << 19) - 1)
        self.assertEqual((meta >> 1) & 0x7, 2)
        self.assertEqual(((meta >> 3) & 0xFFFF) & ~0x3, 0x180)

        document["operations"][0]["fields"]["complex"]["rows"] = 2
        with self.assertRaisesRegex(npu_assembler.CompileError, "rows=1"):
            npu_assembler.compile_document(document)

        document["operations"][0]["fields"]["complex"]["rows"] = 1
        document["operations"][0]["fields"]["complex"]["slice_role"] = "bogus"
        with self.assertRaisesRegex(npu_assembler.CompileError, "slice_role"):
            npu_assembler.compile_document(document)

    def test_gather_nd_has_an_inline_p1_payload(self) -> None:
        document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
                "gaddr_bases": {"weight": 0x200000},
            },
            "tensors": {
                "source": {
                    "addr": 0x200100,
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "index": {
                    "addr": 0x1000,
                    "space": "l1",
                    "dtype": "int32",
                },
                "destination": {
                    "addr": 0x2000,
                    "space": "l1",
                    "dtype": "int8",
                },
            },
            "operations": [
                {
                    "name": "gather",
                    "engine": "dma",
                    "opcode": "GATHER_ND",
                    "fields": {
                        "common": {
                            "src0": "source",
                            "aux0": "index",
                            "dst": "destination",
                        },
                        "dma": {
                            "block_count": 3,
                            "block_bytes": 64,
                        },
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        gather = operations[0]
        expected_payload = (
            (0x0A000100 << 52)
            | (0x100 << 36)
            | (0x200 << 20)
            | (2 << 12)
            | 63
        )
        self.assertEqual(gather.opcode, 11)
        self.assertEqual(gather.engine_opcode, 0x28)
        self.assertEqual(gather.payload, expected_payload)
        _low, high = struct.unpack("<QQ", gather.command)
        self.assertEqual((high >> 58) & 0x3F, 11)

        document["tensors"]["source"]["space"] = "l1"
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "source must use ddr"
        ):
            npu_assembler.compile_document(document)

    def test_scatter_nd_mirrors_gather_payload_for_indexed_ddr_write(self) -> None:
        document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
                "gaddr_bases": {"kv": 0x500000},
            },
            "tensors": {
                "source": {
                    "addr": 0x2000,
                    "space": "l1",
                    "dtype": "int8",
                },
                "index": {
                    "addr": 0x1000,
                    "space": "l1",
                    "dtype": "int32",
                },
                "destination": {
                    "addr": 0x500100,
                    "space": "ddr",
                    "base_select": "kv",
                    "dtype": "int8",
                },
            },
            "operations": [
                {
                    "name": "scatter",
                    "engine": "dma",
                    "opcode": "SCATTER_ND",
                    "fields": {
                        "common": {
                            "src0": "source",
                            "aux0": "index",
                            "dst": "destination",
                        },
                        "dma": {"block_count": 2, "block_bytes": 128},
                    },
                }
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        scatter = operations[0]
        expected_payload = (
            (0x0D000100 << 52)
            | (0x100 << 36)
            | (0x200 << 20)
            | (1 << 12)
            | 127
        )
        self.assertEqual(scatter.opcode, 45)
        self.assertEqual(scatter.engine_opcode, 0x29)
        self.assertEqual(scatter.payload, expected_payload)
        _low, high = struct.unpack("<QQ", scatter.command)
        self.assertEqual((high >> 58) & 0x3F, 45)

        document["tensors"]["destination"]["space"] = "l1"
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "destination must use ddr"
        ):
            npu_assembler.compile_document(document)

    def test_global_address_accepts_last_40_bit_byte(self) -> None:
        address_limit = 1 << npu_assembler.AXI_ADDR_BITS
        window_base = address_limit - (1 << 24)
        document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
                "axi_addr_bits": 40,
                "gaddr_bases": {"output": window_base},
            },
            "tensors": {
                "destination": {
                    "addr": address_limit - 1,
                    "space": "ddr",
                    "base_select": "output",
                    "dtype": "int8",
                    "region_bytes": 1,
                },
            },
            "operations": [
                {
                    "name": "fill",
                    "engine": "dma",
                    "opcode": "FILL",
                    "fields": {
                        "common": {"dst": "destination"},
                        "dma": {"shape": [1], "fill_value": 0},
                    },
                },
            ],
        }
        operations, _commands = npu_assembler.compile_document(document)
        encoded_reference = (operations[0].payload >> 52) & 0x0FFFFFFF
        self.assertEqual(
            encoded_reference,
            (1 << 27) | (4 << 24) | 0xFFFFFF,
        )

    def test_global_address_rejects_bit40_and_region_overrun(self) -> None:
        address_limit = 1 << npu_assembler.AXI_ADDR_BITS
        base_document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
                "axi_addr_bits": 40,
            },
            "tensors": {
                "unused": {
                    "addr": address_limit,
                    "space": "ddr",
                    "dtype": "int8",
                    "region_bytes": 1,
                },
            },
            "operations": [],
        }
        with self.assertRaisesRegex(
            npu_assembler.CompileError, r"below 2\^40"
        ):
            npu_assembler.compile_document(base_document)

        base_document["tensors"]["unused"]["addr"] = address_limit - 1
        base_document["tensors"]["unused"]["region_bytes"] = 2
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "exceeds the 40-bit"
        ):
            npu_assembler.compile_document(base_document)

        base_document["tensors"]["unused"]["region_bytes"] = 1
        base_document["target"]["axi_addr_bits"] = 48
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "outside 40..40"
        ):
            npu_assembler.compile_document(base_document)

        base_document["target"]["axi_addr_bits"] = 40
        base_document["target"]["gaddr_bases"] = {
            "input": address_limit
        }
        base_document["tensors"] = {}
        with self.assertRaisesRegex(
            npu_assembler.CompileError, r"gaddr_bases\.input"
        ):
            npu_assembler.compile_document(base_document)

        base_document["target"]["gaddr_bases"] = {"input": 1}
        with self.assertRaisesRegex(
            npu_assembler.CompileError, r"aligned to 8 bytes"
        ):
            npu_assembler.compile_document(base_document)

    def test_matrix_shift_and_dimensions_are_checked(self) -> None:
        document = self.example("int8_regression.json")
        matrix = document["operations"][1]["fields"]["matrix"]
        matrix["requant_shift"] = 5
        operations, _commands = npu_assembler.compile_document(document)
        self.assertEqual(operations[1].payload & 0x1F, 5)
        matrix["requant_shift"] = 32
        with self.assertRaisesRegex(npu_assembler.CompileError, "0..31"):
            npu_assembler.compile_document(document)
        matrix["requant_shift"] = 0
        matrix["m"] = 65
        with self.assertRaisesRegex(npu_assembler.CompileError, "1..64"):
            npu_assembler.compile_document(document)

    def test_external_descriptor_input_is_rejected(self) -> None:
        document = self.example("int8_regression.json")
        operation = document["operations"][0]
        operation["descriptor"] = operation.pop("fields")
        with self.assertRaisesRegex(npu_assembler.CompileError, "fields object"):
            npu_assembler.compile_document(document)

    def test_mqr4_descriptor_artifact_and_opcode48(self) -> None:
        tensors = {
            "source": {"addr": 0x1000, "space": "l1", "dtype": "int32", "region_bytes": 1024},
            "weights": {"addr": 0x10000, "space": "ddr", "dtype": "int4", "region_bytes": 2048},
            "profile": {"addr": 0x20000, "space": "ddr", "dtype": "int4", "region_bytes": 112},
            "output": {"addr": 0x3000, "space": "l1", "dtype": "int16", "region_bytes": 6},
            "activation": {"addr": 0x2000, "space": "l1", "dtype": "int8", "region_bytes": 256},
            "wide": {"addr": 0x21000, "space": "ddr", "dtype": "int32", "region_bytes": 48},
            "shifts": {"addr": 0x3100, "space": "l1", "dtype": "int8", "region_bytes": 3},
            "bias": {"addr": 0x22000, "space": "ddr", "dtype": "int32", "region_bytes": 12},
            "scale": {"addr": 0x3200, "space": "l1", "dtype": "int32", "region_bytes": 4},
        }
        document = {
            "schema_version": 1,
            "target": {"command_format": "cmd128"},
            "tensors": tensors,
            "operations": [{
                "name": "mqr4",
                "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "fields": {
                    "common": {
                        "src0": "source", "src1": "weights", "src2": "profile",
                        "dst": "output", "aux0": "activation", "aux1": "wide",
                    },
                    "matrix": {
                        "descriptor_addr": 0x4000, "n": 3, "k": 256,
                        "common_shifts": "shifts", "bias": "bias",
                        "output_scale": "scale",
                    },
                },
            }],
        }
        operations, commands = npu_assembler.compile_document(document)
        self.assertEqual(len(commands), 16)
        low, high = struct.unpack("<QQ", commands)
        self.assertEqual(low, 0x4000)
        self.assertEqual((high >> 58) & 0x3F, 48)
        self.assertEqual((high >> 16) & 3, 2)
        descriptor = operations[0].descriptor
        self.assertEqual(len(descriptor), 256)
        self.assertEqual(descriptor[:4], bytes((1, 2, 0, 1)))
        self.assertEqual(struct.unpack_from("<I", descriptor, 0x38)[0], 0x10C2)
        self.assertEqual(struct.unpack_from("<III", descriptor, 0x40), (1, 3, 256))
        self.assertEqual(struct.unpack_from("<III", descriptor, 0x50), (0, 3, 0))

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "mqr4.json"
            output = Path(temporary) / "out"
            output.mkdir()
            source.write_text(json.dumps(document), encoding="utf-8")
            artifacts, _ = npu_assembler.output_artifacts(source, output, True)
            names = {artifact.path.name for artifact in artifacts}
            self.assertIn("mqr4.desc.bin", names)
            manifest = json.loads(next(
                artifact.content for artifact in artifacts
                if artifact.path.name == "mqr4.manifest.json"
            ))
            self.assertEqual(manifest["external_descriptor_bytes"], 256)
            self.assertEqual(manifest["operations"][0]["descriptor_addr"], "0x0000004000")

    def test_mqr4_continuation_encodes_four_l1_addresses(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": "cmd128"},
            "tensors": {
                "source": {"addr": 0x1000, "space": "l1", "dtype": "int32",
                           "region_bytes": 1024},
                "weights": {"addr": 0x16000, "space": "l1", "dtype": "int4",
                            "region_bytes": 7168},
                "profile": {"addr": 0x54000, "space": "l1", "dtype": "int4",
                            "region_bytes": 512},
                "output": {"addr": 0xE1020, "space": "l1", "dtype": "int16",
                           "region_bytes": 32},
                "codes": {"addr": 0x14C00, "space": "l1", "dtype": "int8",
                          "region_bytes": 896},
                "wide": {"addr": 0xE4080, "space": "l1", "dtype": "int32",
                         "region_bytes": 128},
            },
            "operations": [{
                "name": "continue",
                "engine": "matrix",
                "opcode": "MQR4_CONTINUE",
                "fields": {
                    "common": {
                        "src0": "source", "src1": "weights", "src2": "profile",
                        "dst": "output", "aux0": "codes", "aux1": "wide",
                    },
                    "matrix": {
                        "descriptor_version": 3,
                        "phase": "final", "n": 48, "k": 896,
                        "tile_column_base": 16, "tile_columns": 16,
                    },
                },
            }],
        }
        operations, commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", commands)
        payload = low | ((high & 0xFFFF) << 64)
        self.assertEqual((high >> 58) & 0x3F, 54)
        self.assertEqual((high >> 16) & 3, 2)
        self.assertEqual(payload & 0xFFFFF, 0x16000)
        self.assertEqual((payload >> 20) & 0xFFFFF, 0x54000)
        self.assertEqual((payload >> 40) & 0xFFFFF, 0xE4080)
        self.assertEqual((payload >> 60) & 0xFFFFF, 0xE1020)
        self.assertEqual(operations[0].engine_opcode, 0x47)
        self.assertEqual(operations[0].descriptor, b"")

    def test_mqr4_batch_v4_encodes_row_count_and_compact_ranges(self) -> None:
        tensors = {
            "source": {"addr": 0x1000, "space": "l1", "dtype": "int32",
                       "region_bytes": 2048},
            "weights": {"addr": 0x2000, "space": "l1", "dtype": "int4",
                        "region_bytes": 2048},
            "profile": {"addr": 0x3000, "space": "l1", "dtype": "int4",
                        "region_bytes": 192},
            "output": {"addr": 0x4000, "space": "l1", "dtype": "int16",
                       "region_bytes": 64},
            "codes": {"addr": 0x5000, "space": "l1", "dtype": "int8",
                      "region_bytes": 512},
            "wide": {"addr": 0x6000, "space": "l1", "dtype": "int32",
                     "region_bytes": 256},
            "shifts": {"addr": 0x7000, "space": "l1", "dtype": "int8",
                       "region_bytes": 32},
            "state": {"addr": 0x8000, "space": "l1", "dtype": "int8",
                      "region_bytes": 128},
            "summaries": {"addr": 0x8100, "space": "l1", "dtype": "int32",
                          "region_bytes": 64},
            "scale": {"addr": 0x9000, "space": "l1", "dtype": "int32",
                      "region_bytes": 8},
        }
        operation = {
            "name": "batch_accum", "engine": "matrix", "opcode": "MQR4_GEMM",
            "fields": {
                "common": {"src0": "source", "src1": "weights",
                           "src2": "profile", "dst": "output",
                           "aux0": "codes", "aux1": "wide"},
                "matrix": {"descriptor_version": 4, "rows": 2,
                           "phase": "accum", "n": 16, "k": 256,
                           "tile_column_base": 0, "tile_columns": 16,
                           "first_tile": True, "last_tile": True,
                           "total_tiles": 1, "common_shifts": "shifts",
                           "state": "state", "summaries": "summaries",
                           "output_scale": "scale", "profile_entry_bytes": 4,
                           "descriptor_addr": 0xA000},
            },
        }
        document = {"schema_version": 1,
                    "target": {"command_format": "cmd128"},
                    "tensors": tensors, "operations": [operation]}
        operations, _ = npu_assembler.compile_document(document)
        descriptor = operations[0].descriptor
        self.assertEqual(descriptor[0], 4)
        self.assertEqual(struct.unpack_from("<III", descriptor, 0x40),
                         (2, 16, 256))
        self.assertEqual(struct.unpack_from("<Q", descriptor, 0x80)[0], 512)
        self.assertEqual(struct.unpack_from("<I", descriptor, 0xC0)[0], 128)
        operation["fields"]["matrix"]["rows"] = 1
        with self.assertRaises(npu_assembler.CompileError):
            npu_assembler.compile_document(document)

    def test_dynamic_a8_is_external_descriptor_only(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": "cmd128"},
            "tensors": {
                "source": {"addr": 0x1000, "space": "l1", "dtype": "int32",
                           "region_bytes": 1024},
                "state": {"addr": 0x2000, "space": "l1", "dtype": "int8",
                          "region_bytes": 64},
                "codes": {"addr": 0x3000, "space": "l1", "dtype": "int8",
                          "region_bytes": 256},
            },
            "operations": [{
                "name": "dynamic_a8", "engine": "complex",
                "opcode": "DYNAMIC_A8",
                "fields": {
                    "common": {"src0": "source", "src1": "state", "dst": "codes"},
                    "complex": {"descriptor_addr": 0x8000, "rows": 1,
                                "length": 256, "user_tag": 0x12345678},
                },
            }],
        }
        operations, commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", commands)
        descriptor = operations[0].descriptor
        self.assertEqual(low, 0x8000)
        self.assertEqual((high >> 58) & 0x3F, 50)
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual(descriptor[:4], bytes((1, 4, 0, 1)))
        self.assertEqual(struct.unpack_from("<I", descriptor, 0x38)[0], 0x00011046)
        self.assertEqual(struct.unpack_from("<IIII", descriptor, 0x40),
                         (1, 256, 256, 24))
        self.assertEqual(struct.unpack_from("<IIII", descriptor, 0x50),
                         (1024, 64, 0, 256))
        self.assertEqual(descriptor[0x60:], bytes(0xA0))

        document["tensors"]["source"].update(
            {"dtype": "int8", "region_bytes": 256}
        )
        operations, commands = npu_assembler.compile_document(document)
        _low, high = struct.unpack("<QQ", commands)
        descriptor = operations[0].descriptor
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual(struct.unpack_from("<I", descriptor, 0x38)[0], 0x00011045)
        self.assertEqual(struct.unpack_from("<IIII", descriptor, 0x50),
                         (256, 64, 0, 256))

    def test_dynamic_a8_inline_has_no_descriptor_and_static_payload(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": "cmd128"},
            "tensors": {
                "source": {"addr": 0x1000, "space": "l1", "dtype": "int32",
                           "region_bytes": 512},
                "state": {"addr": 0x2000, "space": "l1", "dtype": "int8",
                          "region_bytes": 64},
                "codes": {"addr": 0x3000, "space": "l1", "dtype": "int8",
                          "region_bytes": 128},
            },
            "operations": [{
                "name": "dynamic_a8_inline", "engine": "complex",
                "opcode": "DYNAMIC_A8_INLINE",
                "fields": {
                    "common": {"src0": "source", "src1": "state",
                               "dst": "codes"},
                    "complex": {"length": 128},
                },
            }],
        }
        operations, commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", commands)
        payload = low | ((high & 0xFFFF) << 64)
        self.assertEqual((high >> 58) & 0x3F, 56)
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual(payload & 0xFFFFF, 0x1000)
        self.assertEqual((payload >> 20) & 0xFFFFF, 0x2000)
        self.assertEqual((payload >> 40) & 0xFFFFF, 0x3000)
        self.assertEqual((payload >> 60) & 0x1FFF, 128)
        self.assertEqual((payload >> 73) & 0x3, 2)
        self.assertEqual(payload >> 75, 0)
        self.assertEqual(operations[0].descriptor, b"")

    def test_rms_a8_reuses_dynamic_descriptor_command(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": "cmd128"},
            "tensors": {
                "residual": {"addr": 0x1000, "space": "l1", "dtype": "int16",
                             "region_bytes": 1792},
                "gamma": {"addr": 0x2000, "space": "l1", "dtype": "int16",
                          "region_bytes": 1792},
                "state": {"addr": 0x3000, "space": "l1", "dtype": "int8",
                          "region_bytes": 64},
                "qparams": {"addr": 0x3080, "space": "l1", "dtype": "int8",
                            "region_bytes": 64},
                "codes": {"addr": 0x4000, "space": "l1", "dtype": "int8",
                          "region_bytes": 896},
            },
            "operations": [{
                "name": "rms_a8", "engine": "complex", "opcode": "RMS_A8",
                "fields": {
                    "common": {"src0": "residual", "src1": "gamma",
                               "src2": "state", "quant_params": "qparams",
                               "dst": "codes"},
                    "complex": {"descriptor_addr": 0x9000, "rows": 1,
                                "length": 896, "user_tag": 0x52534D41},
                },
            }],
        }
        operations, commands = npu_assembler.compile_document(document)
        low, high = struct.unpack("<QQ", commands)
        descriptor = operations[0].descriptor
        self.assertEqual(low, 0x9000)
        self.assertEqual((high >> 58) & 0x3F, 50)
        self.assertEqual((high >> 16) & 0x3, 2)
        self.assertEqual(descriptor[:4], bytes((1, 4, 0, 1)))
        self.assertEqual(struct.unpack_from("<QQQQQQ", descriptor, 0x08),
                         (0x1000, 0x2000, 0x3000, 0x4000, 0x3080, 0))
        self.assertEqual(struct.unpack_from("<I", descriptor, 0x38)[0],
                         0x0001105F)
        self.assertEqual(struct.unpack_from("<IIII", descriptor, 0x40),
                         (1, 896, 896, 25))
        self.assertEqual(struct.unpack_from("<IIII", descriptor, 0x50),
                         (1792, 1792, 64, 896))
        self.assertEqual(descriptor[0x60:], bytes(0xA0))

    def test_artifacts_have_no_descriptor_file_and_check_is_stable(self) -> None:
        for source_name in ("int8_regression.json", "int16_regression.json"):
            with self.subTest(source=source_name), tempfile.TemporaryDirectory() as temporary:
                source = ROOT / "examples" / source_name
                output = Path(temporary)
                self.assertEqual(
                    npu_assembler.main(
                        [
                            str(source),
                            "--output-dir",
                            str(output),
                            "--emit-c-header",
                        ]
                    ),
                    0,
                )
                before = {
                    path.name: path.read_bytes()
                    for path in output.iterdir()
                    if path.is_file()
                }
                self.assertFalse(any(name.endswith(".desc.bin") for name in before))
                self.assertEqual(
                    npu_assembler.main(
                        [
                            str(source),
                            "--output-dir",
                            str(output),
                            "--emit-c-header",
                            "--check",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    before,
                    {
                        path.name: path.read_bytes()
                        for path in output.iterdir()
                        if path.is_file()
                    },
                )

    def test_compiler_managed_command_id_reuse_is_explicit(self) -> None:
        document = {
            "schema_version": 1,
            "target": {
                "command_format": npu_assembler.COMMAND_FORMAT,
            },
            "tensors": {},
            "operations": [
                {
                    "name": "first",
                    "command_id": 3,
                    "engine": "control",
                    "opcode": "NOP",
                    "fields": {"control": {}},
                },
                {
                    "name": "second",
                    "command_id": 3,
                    "engine": "control",
                    "opcode": "NOP",
                    "fields": {"control": {}},
                },
            ],
        }
        with self.assertRaisesRegex(
            npu_assembler.CompileError, "duplicate command ID"
        ):
            npu_assembler.compile_document(document)

        document["target"][
            "compiler_managed_command_id_reuse"
        ] = True
        operations, image = npu_assembler.compile_document(document)
        self.assertEqual([item.command_id for item in operations], [3, 3])
        self.assertEqual(len(image), 32)

    def test_forward_dependency_is_rejected(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {},
            "operations": [
                {
                    "name": "first",
                    "engine": "control",
                    "opcode": "NOP",
                    "depends_on": ["later"],
                    "fields": {"control": {}},
                },
                {
                    "name": "later",
                    "engine": "control",
                    "opcode": "NOP",
                    "fields": {"control": {}},
                },
            ],
        }
        with self.assertRaisesRegex(npu_assembler.CompileError, "earlier operation"):
            npu_assembler.compile_document(document)


if __name__ == "__main__":
    unittest.main()
