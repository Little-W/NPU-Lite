"""Frozen-ISA tests for the MQR4 v2 FP32 bias epilogue."""

from __future__ import annotations

import struct
import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_w4a8_lowering import (
    build_mqr4_v2_tiled_document,
)
from compiler.tvm_backend.mqr4_bias_epilogue import (
    Mqr4BiasEpilogueError,
    add_mqr4_v2_bias_epilogue,
    add_mqr4_v2_batched_bias_epilogue,
    pack_mqr4_bias_epilogue_constants,
)


def _document(name: str, n: int) -> dict:
    return build_mqr4_v2_tiled_document(
        name=name,
        k=896,
        n=n,
        source_ddr=0x0001_0000,
        weight_ddr=0x0002_0000,
        profile_ddr=0x0010_0000,
        state_ddr=0x0018_0000,
        output_ddr=0x0019_0000,
        descriptor_ddr=0x0020_0000,
        wide_spill_ddr=0x0030_0000,
        shift_spill_ddr=0x0040_0000,
        source_l1=0x10000,
        weight_l1=0x16000,
        profile_l1=0x1F800,
        state_l1=0x20B40,
        codes_l1=0x14C00,
        wide_l1=0x20B80,
        shifts_l1=0x33B80,
        summaries_l1=0x34E80,
        output_l1=0x37480,
        output_scale_l1=0x374C0,
    )


def _add_epilogue(document: dict, name: str, n: int) -> dict:
    return add_mqr4_v2_bias_epilogue(
        document,
        name=name,
        n=n,
        bias_ddr=0x0050_0000,
        ones_ddr=0x0060_0000,
        output_ddr=0x0070_0000,
        widened_l1=0x38000,
        fp32_output_l1=0x38100,
        ones_l1=0x38200,
    )


class Mqr4BiasEpilogueTests(unittest.TestCase):
    def test_constants_support_compile_time_output_scaling(self) -> None:
        bias, multiplicands = pack_mqr4_bias_epilogue_constants(
            [2.0, -4.0], ones_count=4, multiplicand=0.25
        )
        self.assertEqual(struct.unpack("<2f", bias), (2.0, -4.0))
        self.assertEqual(
            struct.unpack("<4f", multiplicands),
            (0.25, 0.25, 0.25, 0.25),
        )

    def test_contiguous_final_batches_replace_per_tile_epilogue(self) -> None:
        name = "q_proj"
        original = build_mqr4_v2_tiled_document(
            name=name, k=896, n=896,
            source_ddr=0x10000, weight_ddr=0x20000,
            profile_ddr=0x100000, state_ddr=0x180000,
            output_ddr=0x190000, descriptor_ddr=0x200000,
            wide_spill_ddr=0x300000, shift_spill_ddr=0x400000,
            source_l1=0x10000, weight_l1=0x16000,
            profile_l1=0x1F800, state_l1=0x20B40,
            codes_l1=0x14C00, wide_l1=0x20B80,
            shifts_l1=0x33B80, summaries_l1=0x34E80,
            output_l1=0x37480, output_l1_alt=0x37500,
            final_output_l1=0x50000,
            output_scale_l1=0x374C0,
        )
        document = add_mqr4_v2_batched_bias_epilogue(
            original, name=name, n=896,
            bias_ddr=0x500000, ones_ddr=0x600000,
            output_ddr=0x700000, widened_l1=0x54000,
            fp32_output_l1=0x58000, ones_l1=0x5C000,
        )
        self.assertEqual(document["tensors"]["output_1"]["addr"], 0x37500)
        self.assertEqual(
            document["tensors"]["final_output_1"]["addr"], 0x50020
        )
        operations = {item["name"]: item for item in document["operations"]}
        self.assertNotIn("q_proj_dma_output_0", operations)
        self.assertEqual(
            operations["q_proj_final_1"]["fields"]["common"]["dst"],
            "final_output_1",
        )
        self.assertEqual(
            operations["q_proj_final_16"]["depends_on"],
            ["q_proj_final_15"],
        )
        self.assertEqual(
            operations["q_proj_bias_epilogue_widen_batch_0"]["fields"]["dma"],
            {"shape": [256], "count": 256},
        )
        self.assertEqual(
            operations["q_proj_bias_epilogue_load_ones"]["fields"]["dma"],
            {"shape": [256], "count": 256},
        )
        self.assertNotIn(
            "depends_on", operations["q_proj_bias_epilogue_load_ones"]
        )
        self.assertIn(
            "q_proj_bias_epilogue_load_ones",
            operations["q_proj_bias_epilogue_mac_batch_0"]["depends_on"],
        )
        self.assertEqual(
            operations["q_proj_bias_epilogue_mac_batch_3"]["fields"]["complex"]["length"],
            128,
        )
        self.assertEqual(
            document["metadata"]["mqr4_bias_epilogue"]["batches"], 4
        )
        for operation in document["operations"]:
            operation.pop("depends_on", None)
            operation["flags"] = {"ordered": True}
        compiled, _ = npu_assembler.compile_document(document)
        names = {item.name: item for item in compiled}
        self.assertEqual(
            names["q_proj_bias_epilogue_mac_batch_0"].engine_opcode, 0x8B
        )
        self.assertEqual(
            sum("bias_epilogue_mac_batch" in item.name for item in compiled), 4
        )

    def test_double_buffered_wave_exposes_matrix_complex_overlap(self) -> None:
        name = "q_proj"
        original = build_mqr4_v2_tiled_document(
            name=name, k=896, n=48,
            source_ddr=0x10000, weight_ddr=0x20000,
            profile_ddr=0x100000, state_ddr=0x180000,
            output_ddr=0x190000, descriptor_ddr=0x200000,
            wide_spill_ddr=0x300000, shift_spill_ddr=0x400000,
            source_l1=0x10000, weight_l1=0x16000,
            profile_l1=0x1F800, state_l1=0x20B40,
            codes_l1=0x14C00, wide_l1=0x20B80,
            shifts_l1=0x33B80, summaries_l1=0x34E80,
            output_l1=0x37480, output_l1_alt=0x37500,
            output_scale_l1=0x374C0,
        )
        document = add_mqr4_v2_bias_epilogue(
            original, name=name, n=48,
            bias_ddr=0x500000, ones_ddr=0x600000,
            output_ddr=0x700000, widened_l1=0x38000,
            fp32_output_l1=0x38100, ones_l1=0x38200,
            widened_l1_alt=0x38300, fp32_output_l1_alt=0x38400,
        )
        tensors = document["tensors"]
        self.assertEqual(tensors["output_0"]["addr"], 0x37480)
        self.assertEqual(tensors["output_1"]["addr"], 0x37500)
        self.assertEqual(
            tensors["q_proj_bias_epilogue_fp32_output_alt"]["addr"],
            0x38400,
        )
        operations = {item["name"]: item for item in document["operations"]}
        self.assertEqual(
            operations["q_proj_final_1"]["depends_on"],
            ["q_proj_final_0"],
        )
        self.assertEqual(
            operations["q_proj_final_2"]["depends_on"],
            ["q_proj_final_1", "q_proj_bias_epilogue_widen_0"],
        )
        self.assertEqual(
            operations["q_proj_bias_epilogue_widen_2"]["depends_on"],
            ["q_proj_final_2", "q_proj_bias_epilogue_mac_0"],
        )
        self.assertEqual(
            operations["q_proj_bias_epilogue_preload_2"]["depends_on"],
            ["q_proj_bias_epilogue_widen_2", "q_proj_dma_output_0"],
        )
        self.assertTrue(
            document["metadata"]["mqr4_bias_epilogue"]["double_buffered"]
        )

    def test_qkv_compile_to_dma_widen_and_existing_fp32_mac(self) -> None:
        for name, n in (("q_proj", 896), ("k_proj", 128), ("v_proj", 128)):
            with self.subTest(name=name):
                original = _document(name, n)
                document = _add_epilogue(original, name, n)
                # The full-token composer uses this frozen in-order stream
                # form so a wide projection does not consume one event ID
                # per edge of a hundreds-command Linear chain.
                for operation in document["operations"]:
                    operation.pop("depends_on", None)
                    operation["flags"] = {"ordered": True}
                compiled, image = npu_assembler.compile_document(document)
                tiles = (n + 15) // 16

                self.assertEqual(original["tensors"]["output_scale"]["region_bytes"], 4)
                self.assertEqual(document["tensors"]["output_scale"]["region_bytes"], 16)
                self.assertEqual(len(image), 16 * len(compiled))
                self.assertEqual(
                    document["metadata"]["mqr4_bias_epilogue"]["contract"],
                    "int16-sign-extend.fp32-mac-row-scale-bias.v2",
                )
                self.assertFalse(
                    document["metadata"]["mqr4_bias_epilogue"][
                        "matrix_descriptor_extended"
                    ]
                )

                # MQR4_GEMM, CONTINUE and INLINE share one wire opcode. Only
                # the descriptor-bearing GEMM entry has a descriptor image;
                # continuation/inline entries intentionally carry none.
                matrix = [
                    item for item in compiled
                    if item.engine_opcode == 0x47 and item.descriptor
                ]
                self.assertTrue(matrix)
                # The legacy bias address/size slots remain zero in every MQR4
                # descriptor; the epilogue does not alter the Matrix ABI.
                self.assertTrue(
                    all(struct.unpack_from("<Q", item.descriptor, 0x98)[0] == 0
                        for item in matrix)
                )
                self.assertTrue(
                    all(struct.unpack_from("<I", item.descriptor, 0xAC)[0] == 0
                        for item in matrix)
                )

                by_name = {item.name: item for item in compiled}
                for tile in range(tiles):
                    widen = by_name[f"{name}_bias_epilogue_widen_{tile}"]
                    _low, high = struct.unpack("<QQ", widen.command)
                    self.assertEqual((high >> 16) & 0x3, 3)  # INT16 source
                    self.assertEqual((widen.payload >> 2) & 0x3, 2)  # INT32 dest

                    mac = by_name[f"{name}_bias_epilogue_mac_{tile}"]
                    self.assertEqual(mac.engine_opcode, 0x8B)
                    self.assertEqual(mac.payload & 0x7, 0x7)
                    self.assertEqual(
                        (mac.payload >> 3) & 0xFFFF,
                        document["tensors"]["output_scale"]["addr"] >> 4,
                    )
                    store = by_name[f"{name}_dma_output_{tile}"]
                    _low, high = struct.unpack("<QQ", store.command)
                    self.assertEqual((high >> 16) & 0x3, 2)
                    self.assertEqual((store.payload >> 2) & 0x3, 2)

    def test_bias_free_tiles_use_overwrite_scale_without_zero_dma(self) -> None:
        document = add_mqr4_v2_bias_epilogue(
            _document("down_proj", 48), name="down_proj", n=48,
            bias_ddr=0x500000, ones_ddr=0x600000,
            output_ddr=0x700000, widened_l1=0x38000,
            fp32_output_l1=0x38100, ones_l1=0x38200,
            bias_present=False,
        )
        self.assertFalse(any(
            "bias_ddr_" in name for name in document["tensors"]
        ))
        self.assertFalse(any(
            "zero" in name for name in document["tensors"]
        ))
        operations = {item["name"]: item for item in document["operations"]}
        for tile in range(3):
            self.assertNotIn(
                f"down_proj_bias_epilogue_preload_{tile}", operations
            )
            mac = operations[f"down_proj_bias_epilogue_mac_{tile}"]
            self.assertEqual(mac["opcode"], "FP32_MUL_SCALE")
            self.assertEqual(
                mac["depends_on"], [f"down_proj_bias_epilogue_widen_{tile}"]
            )
        compiled, _ = npu_assembler.compile_document(document)
        mac_commands = [
            item for item in compiled if "bias_epilogue_mac" in item.name
        ]
        self.assertEqual(len(mac_commands), 3)
        self.assertTrue(all(item.engine_opcode == 0x92 for item in mac_commands))
        self.assertTrue(all(item.opcode == 51 for item in mac_commands))

    def test_preloaded_constants_add_no_dma_or_dependency(self) -> None:
        document = add_mqr4_v2_bias_epilogue(
            _document("down_proj", 48), name="down_proj", n=48,
            bias_ddr=0x500000, ones_ddr=0x600000,
            output_ddr=0x700000, widened_l1=0x38000,
            fp32_output_l1=0x38100, ones_l1=0x38200,
            bias_present=False, ones_preloaded=True,
        )
        self.assertFalse(any(
            "load_ones" in item["name"] or "load_zero" in item["name"]
            for item in document["operations"]
        ))
        self.assertFalse(any(
            name.endswith("bias_epilogue_ones_ddr")
            for name in document["tensors"]
        ))
        operations = {item["name"]: item for item in document["operations"]}
        self.assertEqual(
            operations["down_proj_final_0"]["depends_on"],
            ["down_proj_reduce_0"],
        )

    def test_compile_time_constants_are_raw_finite_fp32(self) -> None:
        bias, ones = pack_mqr4_bias_epilogue_constants(
            [1.0, -2.0, 0.5, 3.0, -0.25]
        )
        self.assertEqual(
            struct.unpack("<5I", bias),
            (0x3F800000, 0xC0000000, 0x3F000000, 0x40400000, 0xBE800000),
        )
        self.assertEqual(struct.unpack("<16I", ones), (0x3F800000,) * 16)
        _bias, wide_ones = pack_mqr4_bias_epilogue_constants(
            [0.0], ones_count=256
        )
        self.assertEqual(len(wide_ones), 1024)
        self.assertEqual(struct.unpack_from("<I", wide_ones, 1020)[0], 0x3F800000)
        with self.assertRaisesRegex(Mqr4BiasEpilogueError, "finite FP32"):
            pack_mqr4_bias_epilogue_constants([float("inf")])

    def test_rejects_misaligned_scale_or_missing_final_store(self) -> None:
        document = _document("q_proj", 17)
        document["tensors"]["output_scale"]["addr"] += 4
        with self.assertRaisesRegex(Mqr4BiasEpilogueError, "output_scale"):
            _add_epilogue(document, "q_proj", 17)

        document = _document("q_proj", 17)
        document["operations"] = [
            item for item in document["operations"]
            if item["name"] != "q_proj_dma_output_1"
        ]
        with self.assertRaisesRegex(Mqr4BiasEpilogueError, "expected 2"):
            _add_epilogue(document, "q_proj", 17)

        document = _document("q_proj", 17)
        with self.assertRaisesRegex(
            Mqr4BiasEpilogueError, "distinct Matrix output buffers"
        ):
            add_mqr4_v2_bias_epilogue(
                document, name="q_proj", n=17,
                bias_ddr=0x500000, ones_ddr=0x600000,
                output_ddr=0x700000, widened_l1=0x38000,
                fp32_output_l1=0x38100, ones_l1=0x38200,
                widened_l1_alt=0x38300, fp32_output_l1_alt=0x38400,
            )


if __name__ == "__main__":
    unittest.main()
