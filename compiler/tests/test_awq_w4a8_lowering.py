from __future__ import annotations

import re
import struct
import unittest
from pathlib import Path

import numpy as np

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_w4a8_lowering import (
    AWQ_REVERSE_ORDER,
    MatrixRequantProfileWindow,
    build_mqr4_v2_tiled_document,
    lower_awq_w4a8_linear,
    mqr4_v2_l1_capacity,
    pack_m4ts_v2_initial_state,
    pack_mqr4_v2_fixed_profile,
    pack_mqr4_v2_tiled_profiles,
    pack_mqr4_v3_fixed_profile,
    pack_mqr4_v3_tiled_profiles,
    reorder_mqr4_v2_weight_panels,
    unpack_awq_gemm,
)
from compiler.tvm_backend.quantization_contract import (
    MATRIX_COMPACT_REQUANT_RECORD_BYTES,
    MATRIX_REQUANT_MAGIC,
    MATRIX_REQUANT_RECORD_BYTES,
    MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT,
    MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES,
    MATRIX_ULTRA_COMPACT_SHIFT_MIN,
    MatrixRequantEntry,
    MatrixRequantHeader,
    QuantizationContractError,
    pack_matrix_requant_record,
)


def _pack_autoawq_words(logical: np.ndarray) -> np.ndarray:
    """Inverse of AutoAWQ GEMM unpack/reverse-order for test fixtures."""

    values = np.asarray(logical, dtype=np.uint8)
    if values.ndim != 2 or values.shape[1] % 8:
        raise ValueError("test AWQ values must have an eight-column multiple")
    raw = np.empty_like(values)
    for block_start in range(0, values.shape[1], 8):
        for result_lane, raw_lane in enumerate(AWQ_REVERSE_ORDER):
            raw[:, block_start + raw_lane] = values[:, block_start + result_lane]
    words = np.zeros((values.shape[0], values.shape[1] // 8), dtype=np.uint32)
    for lane in range(8):
        words |= raw[:, lane::8].astype(np.uint32) << np.uint32(4 * lane)
    return words.view(np.int32)


def _rne_product(value: int, multiplier: int, shift: int) -> int:
    magnitude = abs(value * multiplier)
    quotient, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return -quotient if value < 0 else quotient


def _signed32(value: int) -> int:
    return struct.unpack("<i", struct.pack("<I", value))[0]


def _header_array_bytes(header: str, symbol: str) -> bytes:
    match = re.search(
        rf"{re.escape(symbol)}\[[0-9]+\]\s*=\s*\{{(.*?)\}};",
        header,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError(f"missing generated fixture array {symbol}")
    return bytes(
        int(value, 16)
        for value in re.findall(r"UINT8_C\(0x([0-9a-f]{2})\)", match.group(1))
    )


class AwqW4A8LoweringTests(unittest.TestCase):
    def test_mqr4_grouped_panel_prefetch_coalesces_four_tiles(self):
        weight_banks = (0x50000, 0x54000)
        profile_banks = (0x58000, 0x59000)
        fragment = build_mqr4_v2_tiled_document(
            name="grouped", k=256, n=128,
            source_ddr=0x100000, weight_ddr=0x200000,
            profile_ddr=0x300000, state_ddr=0x400000,
            output_ddr=0x500000, descriptor_ddr=0x600000,
            wide_spill_ddr=0x700000, shift_spill_ddr=0x800000,
            source_l1=0x10000, weight_l1=weight_banks[0],
            weight_l1_alt=weight_banks[1],
            profile_l1=profile_banks[0], profile_l1_alt=profile_banks[1],
            state_l1=0x40000, codes_l1=0x41000, wide_l1=0x42000,
            shifts_l1=0x43000, summaries_l1=0x44000,
            output_l1=0x45000, output_scale_l1=0x46000,
            final_output_l1=0x48000, profile_entry_bytes=8,
            panel_batch_tiles=4,
        )
        operations = fragment["operations"]
        weight_dma = [op for op in operations if op["name"].startswith(
            "grouped_dma_weight_batch_")]
        profile_dma = [op for op in operations if op["name"].startswith(
            "grouped_dma_profile_batch_")]
        self.assertEqual(len(weight_dma), 2)
        self.assertEqual(len(profile_dma), 2)
        self.assertEqual(
            [op["fields"]["dma"]["count"] for op in weight_dma],
            [4 * 2 * 1024, 4 * 2 * 1024],
        )
        self.assertEqual(
            [op["fields"]["dma"]["count"] for op in profile_dma],
            [4 * (64 + 2 * 16 * 8)] * 2,
        )
        for tile in range(8):
            bank = (tile // 4) & 1
            self.assertEqual(
                fragment["tensors"][f"weight_{tile}"]["addr"],
                weight_banks[bank] + (tile % 4) * 2 * 1024,
            )
        accum = [op for op in operations if op["name"].startswith(
            "grouped_accum_")]
        self.assertEqual(len(accum), 8)
        compiled, _ = npu_assembler.compile_document(fragment)
        self.assertEqual(len(compiled), len(operations))

    def test_mqr4_grouped_panel_prefetch_rejects_overlapping_l1_banks(self):
        with self.assertRaisesRegex(QuantizationContractError, "overlap"):
            build_mqr4_v2_tiled_document(
                name="grouped_bad", k=256, n=128,
                source_ddr=0x100000, weight_ddr=0x200000,
                profile_ddr=0x300000, state_ddr=0x400000,
                output_ddr=0x500000, descriptor_ddr=0x600000,
                wide_spill_ddr=0x700000, shift_spill_ddr=0x800000,
                source_l1=0x10000, weight_l1=0x50000,
                weight_l1_alt=0x54000, profile_l1=0x58000,
                profile_l1_alt=0x58000, state_l1=0x40000,
                codes_l1=0x41000, wide_l1=0x42000,
                shifts_l1=0x43000, summaries_l1=0x44000,
                output_l1=0x45000, output_scale_l1=0x46000,
                final_output_l1=0x48000, panel_batch_tiles=4,
            )

    def test_mqr4_batch_graph_shares_panel_and_keeps_rows_private(self):
        fragment = build_mqr4_v2_tiled_document(
            name="batch", k=256, n=32,
            source_ddr=0x100000, weight_ddr=0x200000,
            profile_ddr=0x300000, state_ddr=0x400000,
            output_ddr=0x500000, descriptor_ddr=0x600000,
            wide_spill_ddr=0x700000, shift_spill_ddr=0x800000,
            source_l1=0x10000, weight_l1=0x20000, profile_l1=0x30000,
            state_l1=0x40000, codes_l1=0x41000, wide_l1=0x42000,
            shifts_l1=0x43000, summaries_l1=0x44000,
            output_l1=0x45000, output_scale_l1=0x46000,
            final_output_l1=0x48000, profile_entry_bytes=4,
            batch_rows=2,
        )
        ops = fragment["operations"]
        dynamic = [op for op in ops if op["opcode"] == "DYNAMIC_A8"]
        self.assertEqual(len(dynamic), 2)
        self.assertEqual({op["fields"]["complex"]["rows"] for op in dynamic}, {1})
        self.assertEqual([op["fields"]["common"]["src0"] for op in dynamic],
                         ["source_row_0", "source_row_1"])
        self.assertEqual([op["fields"]["common"]["dst"] for op in dynamic],
                         ["codes_row_0", "codes_row_1"])
        matrix = [op for op in ops if op["engine"] == "matrix"]
        self.assertTrue(matrix)
        self.assertTrue(all(op["opcode"] == "MQR4_GEMM" for op in matrix))
        self.assertEqual({op["fields"]["matrix"]["descriptor_version"]
                          for op in matrix}, {4})
        self.assertEqual({op["fields"]["matrix"]["rows"] for op in matrix}, {2})
        self.assertEqual(len({op["fields"]["matrix"]["descriptor_addr"]
                              for op in matrix}), len(matrix))
        batch_copy = [op for op in ops if op.get("opcode") == "COPY_1D" and
                             op["name"].endswith("dma_output_batch")
                      ]
        self.assertEqual(len(batch_copy), 1)
        self.assertEqual(batch_copy[0]["fields"]["dma"]["count"], 128)
        self.assertFalse(any(op["name"].endswith("dma_output_0") for op in ops))
        self.assertEqual(fragment["tensors"]["source"]["region_bytes"], 2048)
        self.assertEqual(fragment["tensors"]["state"]["region_bytes"], 128)
        compiled, _ = npu_assembler.compile_document(fragment)
        descriptors = [op.descriptor for op in compiled if op.engine_opcode == 0x47]
        self.assertEqual(len(descriptors), len(matrix))
        self.assertTrue(all(desc[0] == 4 and
                            struct.unpack_from("<I", desc, 0x40)[0] == 2
                            for desc in descriptors))

    def _fixture(self):
        k, n, group_size = 256, 24, 128
        codes = np.fromfunction(
            lambda row, column: (row * 3 + column * 5 + 1) % 16,
            (k, n),
            dtype=int,
        ).astype(np.uint8)
        zero_points = np.fromfunction(
            lambda group, column: (group * 7 + column * 3 + 2) % 16,
            (k // group_size, n),
            dtype=int,
        ).astype(np.uint8)
        scales = np.empty((2, n), dtype=np.float16)
        scales[0, :] = np.float16(0.25)
        scales[1, :] = np.float16(0.125)
        weights = unpack_awq_gemm(
            _pack_autoawq_words(codes),
            _pack_autoawq_words(zero_points),
            scales,
            group_size=group_size,
        )
        return codes, zero_points, weights

    def test_unpack_preserves_official_uint4_and_zero_point_order(self) -> None:
        codes, zero_points, weights = self._fixture()
        np.testing.assert_array_equal(weights.codes, codes)
        np.testing.assert_array_equal(weights.zero_points, zero_points)
        np.testing.assert_array_equal(weights.signed_codes, codes.astype(np.int8) - 8)
        np.testing.assert_array_equal(
            weights.signed_zero_points, zero_points.astype(np.int8) - 8
        )

    def test_profile_allocator_uses_three_nonoverlapping_slots(self) -> None:
        window = MatrixRequantProfileWindow(0x1000, 0x2000)
        self.assertEqual(window.allocate_static(3), (1, 4, 7))
        self.assertEqual(window.allocate_static(21)[-1], 61)
        with self.assertRaisesRegex(QuantizationContractError, "PARAM_L1_LIMIT"):
            window.allocate_static(22)
        with self.assertRaisesRegex(QuantizationContractError, "PARAM_L1_LIMIT"):
            window.record_address(62)
        with self.assertRaisesRegex(QuantizationContractError, "PARAM_L1_LIMIT"):
            MatrixRequantProfileWindow(0x1000, 0x11B8).allocate_static(2)
        with self.assertRaisesRegex(QuantizationContractError, "overlap"):
            window.validate_nonoverlapping((1, 3))

    def test_lowering_stages_mqr1_with_ping_pong_dependencies(self) -> None:
        _, _, weights = self._fixture()
        lowering = lower_awq_w4a8_linear(
            "projection",
            weights,
            activation_scale=0.25,
            activation_zero_point=-3,
            output_scale=0.125,
            output_zero_point=5,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x2000),
        )
        self.assertEqual(len(lowering.matrix_commands), 4)
        self.assertEqual(len(lowering.mqr1_ddr_image), 4 * MATRIX_REQUANT_RECORD_BYTES)
        self.assertEqual(
            [item.requant_profile for item in lowering.matrix_commands],
            [1, 4, 1, 4],
        )
        self.assertEqual(
            [item.output_dtype for item in lowering.matrix_commands],
            ["int32", "int32", "int8", "int8"],
        )
        self.assertEqual(
            [item.accumulate_c for item in lowering.matrix_commands],
            [False, False, True, True],
        )
        self.assertEqual(lowering.parameter_dmas[0].wait_for, ())
        self.assertEqual(lowering.parameter_dmas[1].wait_for, ())
        self.assertEqual(
            lowering.parameter_dmas[2].wait_for,
            (lowering.matrix_commands[0].name,),
        )
        self.assertEqual(
            lowering.matrix_commands[2].wait_for,
            (
                lowering.parameter_dmas[2].name,
                lowering.matrix_commands[0].name,
            ),
        )
        self.assertEqual(
            [item.ddr_address for item in lowering.parameter_dmas],
            [0x80000000 + index * 192 for index in range(4)],
        )
        self.assertEqual(len(lowering.schedule()), 8)
        self.assertEqual(lowering.parameter_contract()["param_lock"], 0)
        self.assertTrue(all(
            item.as_dict()["opcode"] == "COPY_1D"
            and item.as_dict()["conversion"] == "none"
            and item.as_dict()["requires_param_lock"] == 0
            for item in lowering.parameter_dmas
        ))
        document = lowering.assembler_document(
            activation_l1_base=0x4000,
            weight_l1_base=0x5000,
            output_l1_base=0x7000,
            target={
                "axi_addr_bits": 40,
                "gaddr_bases": {"weight": 0x80000000},
            },
        )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(compiled), 8)
        self.assertEqual(len(image), 8 * 16)
        self.assertTrue(all(
            operation.signal_event != npu_assembler.EVENT_NONE
            for operation in compiled[:4]
        ))
        self.assertEqual(
            len({operation.signal_event for operation in compiled[:4]}), 4
        )
        self.assertEqual(compiled[1].wait_events[0], compiled[0].signal_event)
        self.assertEqual(compiled[4].wait_events[0], compiled[0 + 1].signal_event)

    def test_lowering_stages_compact_mqr2_profiles(self) -> None:
        _, _, weights = self._fixture()
        lowering = lower_awq_w4a8_linear(
            "projection",
            weights,
            activation_scale=0.25,
            activation_zero_point=0,
            output_scale=0.125,
            output_zero_point=0,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x2000),
            profile_slots=(1, 3),
            compact_requant_profile=True,
        )
        self.assertEqual(lowering.requant_record_format, "MQR2")
        self.assertEqual(
            len(lowering.mqr1_ddr_image),
            4 * MATRIX_COMPACT_REQUANT_RECORD_BYTES,
        )
        self.assertEqual(
            [item.requant_profile for item in lowering.matrix_commands],
            [1, 3, 1, 3],
        )
        self.assertTrue(all(
            item.compact_requant_profile for item in lowering.matrix_commands
        ))
        self.assertEqual(
            [item.ddr_address for item in lowering.parameter_dmas],
            [0x80000000 + index * 128 for index in range(4)],
        )
        document = lowering.assembler_document(
            activation_l1_base=0x4000,
            weight_l1_base=0x5000,
            output_l1_base=0x7000,
            target={
                "axi_addr_bits": 40,
                "gaddr_bases": {"weight": 0x80000000},
            },
        )
        compiled, _image = npu_assembler.compile_document(document)
        matrix_payloads = [
            operation.payload for operation in compiled
            if operation.engine == "matrix"
        ]
        self.assertEqual(len(matrix_payloads), 4)
        self.assertTrue(all(((payload >> 5) & 1) == 1 for payload in matrix_payloads))

    def test_lowering_stages_ultra_compact_mqr3_profiles(self) -> None:
        _, _, weights = self._fixture()
        lowering = lower_awq_w4a8_linear(
            "projection",
            weights,
            activation_scale=0.25,
            activation_zero_point=0,
            output_scale=0.125,
            output_zero_point=0,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x20000),
            profile_slots=(0x101, 0x102),
            compact_requant_profile=True,
            ultra_compact_requant_profile=True,
        )
        self.assertEqual(lowering.requant_record_format, "MQR3")
        self.assertEqual(
            len(lowering.mqr1_ddr_image),
            4 * MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES,
        )
        self.assertEqual(
            [item.requant_profile for item in lowering.matrix_commands],
            [0x101, 0x102, 0x101, 0x102],
        )
        self.assertTrue(all(
            item.compact_requant_profile and item.ultra_compact_requant_profile
            for item in lowering.matrix_commands
        ))
        self.assertEqual(
            [item.ddr_address for item in lowering.parameter_dmas],
            [0x80000000 + index * 64 for index in range(4)],
        )
        for record_offset in range(0, len(lowering.mqr1_ddr_image), 64):
            record = lowering.mqr1_ddr_image[record_offset : record_offset + 64]
            self.assertEqual(len(record), 64)
            for lane in range(16):
                word = struct.unpack_from("<I", record, lane * 4)[0]
                self.assertNotEqual(word & 0x003FFFFF, 0)
                shift = ((word >> 22) & 0xF) + MATRIX_ULTRA_COMPACT_SHIFT_MIN
                self.assertGreaterEqual(shift, MATRIX_ULTRA_COMPACT_SHIFT_MIN)
                self.assertLessEqual(shift, MATRIX_ULTRA_COMPACT_SHIFT_MIN + 15)

        document = lowering.assembler_document(
            activation_l1_base=0x4000,
            weight_l1_base=0x5000,
            output_l1_base=0x7000,
            target={
                "axi_addr_bits": 40,
                "gaddr_bases": {"weight": 0x80000000},
            },
        )
        compiled, _image = npu_assembler.compile_document(document)
        matrix_payloads = [
            operation.payload for operation in compiled
            if operation.engine == "matrix"
        ]
        self.assertEqual(len(matrix_payloads), 4)
        self.assertTrue(all(((payload >> 5) & 1) == 1 for payload in matrix_payloads))
        self.assertEqual(
            [
                ((payload >> 6) & 0x3F)
                | (((payload >> 30) & 0x3) << 6)
                | (((payload >> 36) & 0x3) << 8)
                for payload in matrix_payloads
            ],
            [0x101, 0x102, 0x101, 0x102],
        )

    def test_mqr3_multiplier_rounding_stays_within_one_output_unit(self) -> None:
        _, _, weights = self._fixture()
        common = dict(
            name="projection",
            weights=weights,
            activation_scale=0.25,
            activation_zero_point=0,
            output_scale=0.125,
            output_zero_point=0,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x20000),
            compact_requant_profile=True,
        )
        mqr2 = lower_awq_w4a8_linear(
            **common,
            profile_slots=(1, 3),
        )
        mqr3 = lower_awq_w4a8_linear(
            **common,
            profile_slots=(0x101, 0x102),
            ultra_compact_requant_profile=True,
        )
        for record_index in range(4):
            record2 = mqr2.mqr1_ddr_image[record_index * 128 : (record_index + 1) * 128]
            record3 = mqr3.mqr1_ddr_image[record_index * 64 : (record_index + 1) * 64]
            for lane in range(16):
                multiplier2, encoded_shift, _zero, _weight_sum = struct.unpack_from(
                    "<IBBh", record2, lane * 8
                )
                shift2 = encoded_shift & 0x3F
                word = struct.unpack_from("<I", record3, lane * 4)[0]
                multiplier3 = (word & 0x003FFFFF) << MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT
                shift3 = ((word >> 22) & 0xF) + MATRIX_ULTRA_COMPACT_SHIFT_MIN
                for accumulator in (-262144, -65537, -1, 0, 1, 65537, 262144):
                    self.assertLessEqual(
                        abs(
                            _rne_product(accumulator, multiplier2, shift2)
                            - _rne_product(accumulator, multiplier3, shift3)
                        ),
                        1,
                    )

    def test_compact_profile_slot_bit_selects_mqr2_or_mqr3(self) -> None:
        _, _, weights = self._fixture()
        common = dict(
            name="projection",
            weights=weights,
            activation_scale=0.25,
            activation_zero_point=0,
            output_scale=0.125,
            output_zero_point=0,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x20000),
            compact_requant_profile=True,
        )
        with self.assertRaisesRegex(QuantizationContractError, "slot bit 8"):
            lower_awq_w4a8_linear(
                **common,
                profile_slots=(0x101, 0x103),
            )
        with self.assertRaisesRegex(QuantizationContractError, "slot bit 8"):
            lower_awq_w4a8_linear(
                **common,
                profile_slots=(1, 2),
                ultra_compact_requant_profile=True,
            )

    def test_mqr1_cmodel_equation_matches_affine_group_sum(self) -> None:
        _, _, weights = self._fixture()
        lowering = lower_awq_w4a8_linear(
            "projection",
            weights,
            activation_scale=0.25,
            activation_zero_point=-3,
            output_scale=0.125,
            output_zero_point=5,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x2000),
            activation_min=-100,
            activation_max=100,
        )
        activations = ((np.arange(weights.k) * 11 + 7) % 255 - 128).astype(np.int8)
        expected = []
        actual = []
        for column in range(weights.n):
            accumulated = 0
            for group_index in range(weights.group_count):
                start = group_index * weights.group_size
                stop = min(start + weights.group_size, weights.k)
                corrected = int(np.sum(
                    (activations[start:stop].astype(np.int64) + 3)
                    * (
                        weights.signed_codes[start:stop, column].astype(np.int64)
                        - int(weights.signed_zero_points[group_index, column])
                    )
                ))
                ratio = 0.25 * float(weights.scales[group_index, column]) / 0.125
                accumulated += int(np.rint(corrected * ratio))
            expected.append(max(-100, min(100, accumulated + 5)))

            tile = column // 16
            lane = column % 16
            accumulated = 0
            for group_index in range(weights.group_count):
                record_index = group_index * 2 + tile
                record = lowering.mqr1_ddr_image[
                    record_index * 192 : (record_index + 1) * 192
                ]
                header = struct.unpack_from("<16I", record, 0)
                self.assertEqual(header[0], MATRIX_REQUANT_MAGIC)
                input_zero_point = _signed32(header[2])
                output_zero_point = _signed32(header[3])
                clamp_min = _signed32(header[4])
                clamp_max = _signed32(header[5])
                multiplier, shift, weight_zero_point, weight_sum = struct.unpack_from(
                    "<IBbh", record, 64 + lane * 8
                )
                start = group_index * weights.group_size
                stop = min(start + weights.group_size, weights.k)
                activation_group = activations[start:stop].astype(np.int64)
                signed_weight = weights.signed_codes[start:stop, column].astype(np.int64)
                raw_dot = int(np.sum(activation_group * signed_weight))
                corrected = (
                    raw_dot
                    - weight_zero_point * int(activation_group.sum())
                    - input_zero_point * weight_sum
                    + (stop - start) * input_zero_point * weight_zero_point
                )
                accumulated += _rne_product(corrected, multiplier, shift)
                if group_index + 1 == weights.group_count:
                    accumulated = max(
                        clamp_min, min(clamp_max, accumulated + output_zero_point)
                    )
            actual.append(accumulated)
        self.assertEqual(actual, expected)

    def test_generated_direct_fields_are_accepted_by_assembler(self) -> None:
        _, _, weights = self._fixture()
        lowering = lower_awq_w4a8_linear(
            "projection",
            weights,
            activation_scale=0.25,
            activation_zero_point=-3,
            output_scale=0.125,
            output_zero_point=5,
            parameter_ddr_base=0x80000000,
            profile_window=MatrixRequantProfileWindow(0x1000, 0x2000),
        )
        generated = lowering.matrix_commands[2]
        payload, dtype = npu_assembler.encode_matrix_payload(
            "DIRECT_GEMM",
            {"src0": "a", "src1": "b", "dst": "c"},
            generated.as_dict()["matrix"],
            {
                "a": {"addr": 0x40, "space": "l1", "dtype": "int8"},
                "b": {"addr": 0x80, "space": "l1", "dtype": "int4"},
                "c": {"addr": 0xC0, "space": "l1", "dtype": "int8"},
            },
            "generated_awq_group",
        )
        self.assertEqual(dtype, 1)
        self.assertEqual((payload >> 3) & 1, 1)
        self.assertEqual((payload >> 6) & 0x3F, generated.requant_profile)
        self.assertEqual(payload & 1, 1)

    def test_committed_mqr1_fixture_is_generated_by_compiler(self) -> None:
        entries = []
        for column in range(16):
            weight_sum = (
                sum(((k * 5 + column * 3 + 1) & 15) - 8 for k in range(17))
                if column < 3 else 0
            )
            entries.append(MatrixRequantEntry(
                multiplier=0x40000000,
                shift=30,
                weight_zero_point=-2,
                weight_sum=weight_sum,
            ))
        expected = pack_matrix_requant_record(
            MatrixRequantHeader(
                output_dtype="int8",
                input_zero_point=-3,
                output_zero_point=3,
                activation_min=-128,
                activation_max=127,
                group_size=17,
                entry_count=16,
                per_output_channel=True,
            ),
            entries,
        )
        header = (
            Path(__file__).resolve().parents[2]
            / "cmodel/tests/generated/awq_mqr1_fixture.h"
        ).read_text(encoding="utf-8")
        actual = _header_array_bytes(header, "npu_test_awq_mqr1_record")
        self.assertEqual(actual, expected)

    def test_committed_cycle_commands_are_assembled_by_compiler(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"axi_addr_bits": 40},
            "tensors": {
                "param_ddr": {
                    "addr": 0x8000,
                    "space": "ddr",
                    "dtype": "int8",
                    "region_bytes": 192,
                },
                "param_l1": {
                    "addr": 0x1040,
                    "space": "l1",
                    "dtype": "int8",
                    "region_bytes": 192,
                },
                "a": {
                    "addr": 0x3000,
                    "space": "l1",
                    "dtype": "int8",
                    "region_bytes": 24,
                },
                "b": {
                    "addr": 0x4000,
                    "space": "l1",
                    "dtype": "int4",
                    "region_bytes": 192,
                },
                "c": {
                    "addr": 0x5000,
                    "space": "l1",
                    "dtype": "int8",
                    "region_bytes": 64,
                },
            },
            "operations": [
                {
                    "name": "stage_mqr1",
                    "engine": "dma",
                    "opcode": "COPY_1D",
                    "fields": {
                        "common": {"src0": "param_ddr", "dst": "param_l1"},
                        "dma": {"shape": [192], "count": 192},
                    },
                },
                {
                    "name": "direct_w4a8",
                    "engine": "matrix",
                    "opcode": "DIRECT_GEMM",
                    "depends_on": ["stage_mqr1"],
                    "fields": {
                        "common": {"src0": "a", "src1": "b", "dst": "c"},
                        "matrix": {
                            "m": 1,
                            "n": 3,
                            "k": 17,
                            "b_int4": True,
                            "compact_a": True,
                            "compact_c": True,
                            "accumulate_c": False,
                            "requant_profile": 1,
                        },
                    },
                },
            ],
        }
        compiled, expected = npu_assembler.compile_document(document)
        self.assertEqual(compiled[0].signal_event, 0)
        self.assertEqual(compiled[1].wait_events[0], 0)
        header = (
            Path(__file__).resolve().parents[2]
            / "cmodel/tests/generated/awq_mqr1_fixture.h"
        ).read_text(encoding="utf-8")
        actual = _header_array_bytes(
            header, "npu_test_awq_mqr1_cycle_commands"
        )
        self.assertEqual(actual, expected)

    def test_noncontiguous_awq_groups_are_rejected(self) -> None:
        codes, zero_points, _ = self._fixture()
        with self.assertRaisesRegex(QuantizationContractError, "contiguous K groups"):
            unpack_awq_gemm(
                _pack_autoawq_words(codes),
                _pack_autoawq_words(zero_points),
                np.ones(zero_points.shape, dtype=np.float16),
                group_size=128,
                g_idx=np.zeros(codes.shape[0], dtype=np.int32),
            )

    def test_mqr4_v3_profile_is_lossless_and_two_entries_per_beat(self) -> None:
        scales = np.asarray(
            [[2.0 ** -8] * 16, [2.0 ** -9] * 16], dtype=np.float64
        )
        zeros = np.asarray(
            [[column % 16 - 8 for column in range(16)], [3] * 16],
            dtype=np.int8,
        )
        profile = pack_mqr4_v3_fixed_profile(scales, zeros, logical_n=17)
        self.assertEqual(len(profile), 64 + 2 * 16 * 4)
        self.assertEqual(
            struct.unpack_from("<8I", profile, 0),
            (0x3452514D, 3, 128, 2, 17, 38, 0, 4),
        )
        for group in range(2):
            for column in range(16):
                word = struct.unpack_from(
                    "<I", profile, 64 + (group * 16 + column) * 4
                )[0]
                multiplier = (1 << 30) | ((word & 0x7FFFFF) << 7)
                zero = (word >> 24) & 0xF
                zero = zero - 16 if zero & 8 else zero
                shift = 38 + (word >> 28)
                expected_shift = 38 if group == 0 else 39
                self.assertEqual((multiplier, shift), (1 << 30, expected_shift))
                self.assertEqual(zero, int(zeros[group, column]))
        tiled, offsets = pack_mqr4_v3_tiled_profiles(
            np.concatenate((scales, scales[:, :1]), axis=1),
            np.concatenate((zeros, zeros[:, :1]), axis=1),
        )
        self.assertEqual(offsets, (0, 192))
        self.assertEqual(len(tiled), 272)
        self.assertEqual(tiled[260:264], bytes(4))
        self.assertEqual(tiled[268:272], bytes(4))

    def test_mqr4_v2_profile_state_and_explicit_dma_graph(self) -> None:
        scales = np.asarray([[0.0035] * 17, [0.00475] * 17], dtype=np.float64)
        zeros = np.asarray([[-3] * 17, [2] * 17], dtype=np.int8)
        profile = pack_mqr4_v2_fixed_profile(scales, zeros)
        self.assertEqual(len(profile), 64 + 2 * 17 * 8)
        self.assertEqual(struct.unpack_from("<8I", profile, 0),
                         (0x3452514D, 2, 128, 2, 17, 0, 0, 8))
        multiplier, shift, zero, reserved0, reserved1 = struct.unpack_from(
            "<iBbBB", profile, 64
        )
        self.assertGreaterEqual(multiplier, 1 << 30)
        self.assertLess(multiplier, 1 << 31)
        self.assertGreater(shift, 0)
        self.assertEqual((zero, reserved0, reserved1), (-3, 0, 0))
        tiled_profile, profile_offsets = pack_mqr4_v2_tiled_profiles(
            scales, zeros
        )
        self.assertEqual(profile_offsets, (0, 320))
        self.assertEqual(len(tiled_profile), 400)
        self.assertEqual(struct.unpack_from("<I", tiled_profile, 16)[0], 17)
        self.assertEqual(struct.unpack_from("<I", tiled_profile, 320 + 16)[0], 17)
        panels = b"".join(bytes((index,)) * 1024 for index in range(4))
        reordered = reorder_mqr4_v2_weight_panels(
            panels, group_count=2, n=17
        )
        self.assertEqual(
            [reordered[index * 1024] for index in range(4)], [0, 2, 1, 3]
        )

        down_capacity = mqr4_v2_l1_capacity(4864, 896)
        lm_head_capacity = mqr4_v2_l1_capacity(896, 151936)
        self.assertEqual(down_capacity["output"], 128)
        self.assertEqual(lm_head_capacity["output"], 128)
        self.assertEqual(down_capacity["weights"], 38 * 1024)
        self.assertEqual(lm_head_capacity["summaries"], 9496 * 32)
        self.assertTrue(down_capacity["fits_one_mib"])
        self.assertTrue(lm_head_capacity["fits_one_mib"])

        state = pack_m4ts_v2_initial_state(total_tiles=2, clipping_ratio=0.93)
        self.assertEqual(len(state), 64)
        self.assertEqual(struct.unpack_from("<IIII", state),
                         (0x5354344D, 2, 0, 2))
        self.assertAlmostEqual(struct.unpack_from("<f", state, 20)[0], 0.93)
        self.assertEqual(state[16:20], bytes(4))
        self.assertEqual(state[24:], bytes(40))
        fixed_state = pack_m4ts_v2_initial_state(
            total_tiles=2, clipping_ratio=0.95, source_scale=0.03125
        )
        self.assertEqual(struct.unpack_from("<f", fixed_state, 16)[0], 0.03125)
        self.assertAlmostEqual(struct.unpack_from("<f", fixed_state, 20)[0], 0.95)
        static_state = pack_m4ts_v2_initial_state(
            total_tiles=1, clipping_ratio=1.0, flags=2
        )
        self.assertEqual(struct.unpack_from("<IIII", static_state),
                         (0x5354344D, 2, 2, 1))
        with self.assertRaisesRegex(QuantizationContractError, "flags"):
            pack_m4ts_v2_initial_state(
                total_tiles=1, clipping_ratio=1.0, flags=4
            )
        with self.assertRaisesRegex(QuantizationContractError, "source_scale"):
            pack_m4ts_v2_initial_state(
                total_tiles=2, clipping_ratio=1.0, source_scale=0.0
            )

        document = build_mqr4_v2_tiled_document(
            name="n17k256", k=256, n=17,
            source_ddr=0x100000, weight_ddr=0x110000,
            profile_ddr=0x120000, state_ddr=0x130000,
            output_ddr=0x140000, descriptor_ddr=0x150000,
            wide_spill_ddr=0x160000, shift_spill_ddr=0x170000,
            source_l1=0x1000, weight_l1=0x10000,
            profile_l1=0x12000, state_l1=0x14000,
            codes_l1=0x14100, wide_l1=0x15000,
            shifts_l1=0x15200, summaries_l1=0x15300,
            output_l1=0x15400, output_scale_l1=0x15500,
            weight_l1_alt=0x18000, profile_l1_alt=0x1A000,
        )
        self.assertEqual(document["tensors"]["output_0"]["region_bytes"], 128)
        self.assertEqual(
            document["tensors"]["output_l1_0_bytes"]["region_bytes"], 128
        )
        operations, commands = npu_assembler.compile_document(document)
        self.assertEqual(len(commands), 14 * 16)
        self.assertEqual(sum(item.engine == "dma" for item in operations), 8)
        self.assertEqual(sum(item.engine == "complex" for item in operations), 1)
        self.assertEqual(sum(item.engine == "matrix" for item in operations), 5)
        self.assertEqual(operations[2].engine_opcode, 0x91)
        self.assertTrue(all(
            item.engine_opcode == 0x20
            for item in operations if item.engine == "dma"
        ))
        self.assertTrue(all(
            item.engine_opcode == 0x47
            for item in operations if item.engine == "matrix"
        ))
        self.assertEqual(len({item.descriptor_addr for item in operations
                              if item.descriptor}), 2)
        dynamic = operations[2].descriptor
        self.assertEqual(struct.unpack_from("<I", dynamic, 0x38)[0], 0x11046)
        self.assertEqual(struct.unpack_from("<IIII", dynamic, 0x40),
                         (1, 256, 256, 24))
        matrix_descriptors = [
            item.descriptor for item in operations
            if item.engine == "matrix" and item.descriptor
        ]
        self.assertEqual([struct.unpack_from("<I", item, 0x58)[0]
                          for item in matrix_descriptors], [1])
        self.assertEqual(
            sum(item.opcode == 54 for item in operations), 2
        )
        self.assertTrue(all(struct.unpack_from("<I", item, 0xB4)[0] == 0
                            for item in matrix_descriptors))
        self.assertEqual(
            [struct.unpack_from("<Q", item, 0x68)[0]
             for item in matrix_descriptors[:1]], [2048]
        )
        self.assertEqual(
            [struct.unpack_from("<Q", item, 0x70)[0]
             for item in matrix_descriptors[:1]], [320]
        )
        names = [item.name for item in operations]
        self.assertFalse(any("wide_spill" in name or "wide_reload" in name
                             or "shifts_spill" in name
                             or "shifts_reload" in name for name in names))
        self.assertEqual(document["tensors"]["wide_0"]["addr"], 0x15000)
        self.assertEqual(document["tensors"]["wide_1"]["addr"], 0x15080)
        self.assertEqual(document["tensors"]["shifts_0"]["addr"], 0x15200)
        self.assertEqual(document["tensors"]["shifts_1"]["addr"], 0x15210)
        self.assertLess(names.index("n17k256_accum_1"),
                        names.index("n17k256_reduce_0"))
        self.assertLess(names.index("n17k256_reduce_0"),
                        names.index("n17k256_final_0"))
        by_name = {item["name"]: item for item in document["operations"]}
        self.assertEqual(document["tensors"]["weight_0"]["addr"], 0x10000)
        self.assertEqual(document["tensors"]["weight_1"]["addr"], 0x18000)
        self.assertEqual(document["tensors"]["profile_0"]["addr"], 0x12000)
        self.assertEqual(document["tensors"]["profile_1"]["addr"], 0x1A000)
        self.assertEqual(by_name["n17k256_dma_weight_1"]["depends_on"],
                         ["n17k256_dma_state"])
        self.assertEqual(set(by_name["n17k256_accum_1"]["depends_on"]),
                         {"n17k256_dma_profile_1", "n17k256_accum_0"})


if __name__ == "__main__":
    unittest.main()
