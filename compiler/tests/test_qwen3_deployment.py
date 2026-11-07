from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.examples.qwen3_int8.export_deployment import (
    MAGIC, TENSOR_DIRECT_INT4, TENSOR_DIRECT_INT8, PackageWriter,
    bpe_merge_pair, complex_elementwise_slices, pack_direct_grouped_matrix_b,
    direct_prefill_column_block, rope_coefficients, tensor_record,
    write_template,
)
from compiler.examples.qwen3_int8.run import (
    RelaxMatmulTemplates, _build_cmodel_library, npu_model_compiler,
    pack_matrix_b,
)
from compiler.tests.test_qwen3_int8 import TVM_IMPORT_ERROR

ROOT = Path(__file__).resolve().parents[2]


def package_b_reference(matrix: np.ndarray, dtype: str) -> bytes:
    """Independent archive-format oracle; native RTL panels use another order."""
    rows, columns = matrix.shape
    lanes = 16 if dtype == "int4" else 4
    groups = (rows + lanes - 1) // lanes
    data = bytearray(((columns + 15) // 16) * groups * 64 * (2 if dtype == "int4" else 1))
    for k in range(rows):
        for n in range(columns):
            base = (n // 16 * groups + k // lanes) * (128 if dtype == "int4" else 64)
            if dtype == "int4":
                data[base + n % 16 * 8 + k % 16 // 2] |= (int(matrix[k, n]) & 15) << (4 * (k % 2))
            else:
                data[base + k % 4 * 16 + n % 16] = int(matrix[k, n]) & 255
    return bytes(data)


class Qwen3DirectWeightLayoutTests(unittest.TestCase):
    def test_bpe_merge_accepts_qwen25_string_encoding(self) -> None:
        self.assertEqual(bpe_merge_pair(["left", "right"]), ("left", "right"))
        self.assertEqual(bpe_merge_pair("Ġ Ġ"), ("Ġ", "Ġ"))
        with self.assertRaisesRegex(RuntimeError, "two-item"):
            bpe_merge_pair("not-a-pair")

    def test_complex_elementwise_slices_cover_qwen25_swiglu_width(self) -> None:
        self.assertEqual(complex_elementwise_slices(4864), (4096, 768))
        self.assertEqual(complex_elementwise_slices(4096), (4096,))
        with self.assertRaisesRegex(RuntimeError, "positive"):
            complex_elementwise_slices(0)

    def test_prefill_column_block_obeys_encoded_matrix_product_limit(self) -> None:
        self.assertEqual(direct_prefill_column_block(16, 4096), 496)
        self.assertEqual(direct_prefill_column_block(32, 4096), 240)
        self.assertEqual(direct_prefill_column_block(64, 4096), 112)
        self.assertLessEqual(16 * direct_prefill_column_block(16, 4096), 8191)

    def test_k_groups_and_column_tiles_are_contiguous(self) -> None:
        rows, columns, group_size = 48, 48, 32
        for dtype in ("int4", "int8"):
            limit = 7 if dtype == "int4" else 127
            matrix = (
                np.arange(rows * columns, dtype=np.int32) % (2 * limit + 1)
                - limit
            ).astype(np.int8).reshape(rows, columns)
            packed = pack_direct_grouped_matrix_b(
                matrix, group_size, dtype=dtype
            )
            cursor = 0
            for start in range(0, rows, group_size):
                group = matrix[start : start + group_size]
                expected = package_b_reference(group, dtype)
                self.assertEqual(
                    packed[cursor : cursor + len(expected)], expected
                )
                cursor += len(expected)
            self.assertEqual(cursor, len(packed))

    def test_direct_weight_packer_splits_qwen25_wide_mlp_columns(self) -> None:
        rows, columns, group_size = 32, 4864, 32
        matrix = np.zeros((rows, columns), dtype=np.int8)
        matrix[:, :4096] = 1
        matrix[:, 4096:] = -1
        packed = pack_direct_grouped_matrix_b(matrix, group_size, dtype="int4")
        expected = b"".join(
            package_b_reference(matrix[:, start : start + 4096], "int4")
            for start in range(0, columns, 4096)
        )
        self.assertEqual(packed, expected)

    def test_archive_padding_and_negative_nibbles(self) -> None:
        for dtype in ("int4", "int8"):
            for rows, columns in ((1, 1), (17, 19), (33, 31)):
                values = (np.arange(rows * columns) % 16 - 8).astype(np.int8).reshape(rows, columns)
                expected = b"".join(package_b_reference(values[k:k+32], dtype)
                                    for k in range(0, rows, 32))
                self.assertEqual(pack_direct_grouped_matrix_b(values, 32, dtype=dtype), expected)


def write_linear_fixture(
    path: Path,
    *,
    column_block: int,
    direct: bool,
    decode_column_block: int = 0,
    prefill_rows: int = 32,
    linear_bits: int = 4,
    quant_group_size: int = 0,
    host_widths=(),
    rope_positions: int = 0,
    include_linear=True,
    direct_weights=False,
    qwen2_profile: bool = False,
) -> None:
    """A real package with Qwen's profile and one small, irregular linear layer."""
    inner, columns = 19, 136
    dtype = f"int{linear_bits}"
    templates = RelaxMatmulTemplates(direct_array_enable=direct, dtype=dtype)
    group_widths = (
        {inner}
        if quant_group_size == 0
        else {
            min(quant_group_size, inner - start)
            for start in range(0, inner, quant_group_size)
        }
    )
    keys = set()
    decode_block = decode_column_block or column_block or columns
    for start in range(0, columns, decode_block):
        width = min(decode_block, columns - start)
        for group_width in group_widths:
            keys.add((1, group_width, width))
    for start in range(0, columns, column_block or columns):
        width = min(column_block or columns, columns - start)
        row_counts = (
            {*range(16, prefill_rows, 16), prefill_rows}
            if column_block else {prefill_rows}
        )
        for template_rows in row_counts:
            if template_rows == 1:
                continue
            for group_width in group_widths:
                keys.add((template_rows, group_width, width))
    programs = [templates.get(*key) for key in sorted(keys)] if include_linear else []
    from compiler.examples.qwen3_int8.host_kernels import compile_host_template
    for width in host_widths:
        programs.extend(compile_host_template(kind, width) for kind in range(1, 7))
        programs.append(compile_host_template(9, width))
        programs.append(compile_host_template(10, width))
    if rope_positions:
        programs.append(compile_host_template(7, 128))
        programs.append(compile_host_template(8, 128))
    writer = PackageWriter(path)
    try:
        writer.reserve(192)
        tensor_count = 2 + int(rope_positions != 0)
        tensors = writer.reserve(tensor_count * 112)
        vocab = writer.reserve(151936 * 16)
        indexes = writer.reserve(len(programs) * 32)
        byte_ids = writer.reserve(256 * 4)
        index_rows = []
        for program in programs:
            offset, count = write_template(writer, program)
            index_rows.append(struct.pack("<4I2Q", program.rows, program.inner,
                                          program.columns, getattr(program, "operation_kind", 0), offset, count))
        writer.pad()
        weight_offset = writer.tell()
        limit = 7 if linear_bits == 4 else 11
        weight = (np.arange(inner * columns) % (2 * limit + 1) - limit).astype(np.int8).reshape(inner, columns)
        packed = (
            pack_direct_grouped_matrix_b(
                weight, quant_group_size or inner, dtype=dtype
            )
            if direct_weights
            else pack_matrix_b(weight, dtype=dtype)
        )
        writer.stream.write(packed)
        writer.pad()
        scale_offset = writer.tell()
        scale_values = np.linspace(0.01, 0.5, columns, dtype="<f4")
        scale_shape = (columns,)
        if quant_group_size:
            scale_values = np.tile(
                scale_values, ((inner + quant_group_size - 1) // quant_group_size, 1)
            )
            scale_shape = scale_values.shape
        scales = np.ascontiguousarray(scale_values, dtype="<f4").tobytes()
        writer.stream.write(scales)
        tensor_rows = [
            tensor_record("test.weight", (
                              TENSOR_DIRECT_INT4 if linear_bits == 4
                              else TENSOR_DIRECT_INT8
                          ) if direct_weights else (
                              4 if linear_bits == 4 else 2
                          ),
                          (columns, inner), weight_offset, len(packed)),
            tensor_record("test.weight:scale", 3, scale_shape,
                          scale_offset, len(scales)),
        ]
        if rope_positions:
            writer.pad()
            rope_offset = writer.tell()
            coefficients = rope_coefficients(rope_positions, 128, 1e6)
            writer.stream.write(coefficients.tobytes())
            tensor_rows.append(
                tensor_record("rope.coefficients", 5, coefficients.shape,
                              rope_offset, coefficients.nbytes)
            )
        writer.write_at(tensors, b"".join(tensor_rows))
        writer.write_at(indexes, b"".join(index_rows))
        header = bytearray(192)
        header[:8] = MAGIC
        struct.pack_into("<IIQ", header, 8, 192, 64, writer.tell())
        profile = (
            (896, 4864, 24, 14, 2, 64)
            if qwen2_profile
            else (1024, 3072, 28, 16, 8, 128)
        )
        struct.pack_into("<10I", header, 24, *profile,
                         151936, linear_bits, 4096, prefill_rows)
        struct.pack_into("<f", header, 64, 1e-6)
        struct.pack_into("<d", header, 72, 1e6)
        struct.pack_into("<8I", header, 80, 151643, 151645, 151644, 151645,
                         tensor_count, 151936, 0, len(programs))
        struct.pack_into("<5Q", header, 112, tensors, vocab, 0, indexes, byte_ids)
        struct.pack_into("<I", header, 152, column_block)
        struct.pack_into("<I", header, 156, decode_column_block)
        struct.pack_into("<I", header, 160, quant_group_size)
        struct.pack_into("<I", header, 164, 1 if qwen2_profile else 2)
        writer.write_at(0, header)
    finally:
        writer.close()


@unittest.skipIf(TVM_IMPORT_ERROR is not None or shutil.which("c++") is None,
                 "TVM and C++ are required")
class Qwen3DeploymentTests(unittest.TestCase):
    def test_native_package_column_blocks_and_legacy_scalar(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            library = directory / "libqwen3_cmodel.so"
            _build_cmodel_library(library)
            binary = directory / "linear_runner"
            subprocess.run([
                "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-DQWEN3_CMODEL_PLATFORM", f"-I{ROOT / 'driver/include'}",
                str(Path(__file__).with_name("qwen3_linear_runtime_runner.cpp")),
                str(library), "-lpcre2-8", "-licuuc", "-ldl", "-o", str(binary),
            ], check=True, capture_output=True, text=True)
            cases = (
                (4, 128, 64, 64, True, 0, False),
                (4, 64, 0, 32, True, 16, False),
                (4, 128, 64, 32, True, 16, True),
                (8, 64, 0, 32, True, 16, True),
                (8, 64, 0, 32, True, 0, False),
                (8, 0, 0, 32, False, 0, False),
            )
            for (linear_bits, column_block, decode_block, prefill_rows,
                 direct, quant_group_size, direct_weights) in cases:
                with self.subTest(
                    linear_bits=linear_bits,
                    column_block=column_block,
                    decode_block=decode_block,
                    prefill_rows=prefill_rows,
                    direct=direct,
                ):
                    package = directory / "fixture.npu"
                    write_linear_fixture(
                        package,
                        column_block=column_block,
                        decode_column_block=decode_block,
                        prefill_rows=prefill_rows,
                        direct=direct,
                        linear_bits=linear_bits,
                        quant_group_size=quant_group_size,
                        direct_weights=direct_weights,
                    )
                    result = subprocess.run(
                        [str(binary), str(package), "cmodel"],
                        capture_output=True,
                        text=True,
                        timeout=90,
                        env={**os.environ, "OMP_NUM_THREADS": "1"},
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("QWEN3_NATIVE_LINEAR PASS", result.stdout)

            package = directory / "qwen25_fixture.npu"
            write_linear_fixture(
                package,
                column_block=64,
                decode_column_block=64,
                prefill_rows=32,
                direct=True,
                linear_bits=4,
                quant_group_size=16,
                direct_weights=True,
                qwen2_profile=True,
            )
            result = subprocess.run(
                [str(binary), str(package), "cmodel"],
                capture_output=True,
                text=True,
                timeout=90,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("QWEN3_NATIVE_LINEAR PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
