from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from compiler.examples.qwen3_int8.prepare_hardware_float_package import rope_fp32_coefficients
from compiler.traditional import npu_assembler


class HardwareReferenceTests(unittest.TestCase):
    def test_raw_silu_cmd128_matches_driver_and_rtl_vector(self) -> None:
        document = {
            "schema_version": 1,
            "target": {"command_format": npu_assembler.COMMAND_FORMAT},
            "tensors": {
                "x": {"addr": 0x1000, "space": "l1", "dtype": "int32"},
                "y": {"addr": 0x1200, "space": "l1", "dtype": "int32"},
            },
            "operations": [{
                "name": "silu_fp32", "engine": "complex", "opcode": "ACT",
                "fields": {"common": {"src0": "x", "dst": "y"},
                           "complex": {"rows": 1, "length": 7,
                                       "function": "silu", "raw_fp32": True}},
            }],
        }
        operations, _ = npu_assembler.compile_document(document)
        self.assertEqual(operations[0].payload & 0x7FFFF, 0x60102)
        document["operations"][0]["fields"]["complex"]["function"] = "sigmoid"
        with self.assertRaisesRegex(npu_assembler.CompileError, "raw_fp32 ACT"):
            npu_assembler.compile_document(document)

    def test_static_rope_covers_last_32k_position(self) -> None:
        table = rope_fp32_coefficients(32768, 64, 1e6)
        self.assertEqual(table.shape, (32768, 64))
        np.testing.assert_array_equal(table[0, :32], np.ones(32, dtype=np.float32))
        np.testing.assert_array_equal(table[0, 32:], np.zeros(32, dtype=np.float32))
        np.testing.assert_allclose(table[-1, :32] ** 2 + table[-1, 32:] ** 2,
                                   1.0, atol=2e-7, rtol=0.0)
        for capacity in (0, 32769):
            with self.assertRaises(ValueError):
                rope_fp32_coefficients(capacity, 64, 1e6)

    def test_package_extension_preserves_existing_weight_bytes(self) -> None:
        for marker in (3, 4):
            with self.subTest(marker=marker):
                self._check_package_extension(marker)

    def _check_package_extension(self, marker: int) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "base.npu"
            destination = Path(directory) / "hardware.npu"
            data = bytearray(512)
            data[:8] = b"QNPUAOT\0"
            struct.pack_into("<Q", data, 16, len(data))
            struct.pack_into("<I", data, 24, 64)
            struct.pack_into("<I", data, 36, 1)
            struct.pack_into("<d", data, 72, 1e6)
            struct.pack_into("<I", data, 96, 1)
            struct.pack_into("<Q", data, 112, 192)
            struct.pack_into("<I", data, 168, marker)
            data[192:199] = b"weights"
            struct.pack_into("<IIIII", data, 192 + 72, 7, 2, 4, 64, 0)
            struct.pack_into("<QQ", data, 192 + 96, 384, 128)
            data[384:] = bytes(range(128))
            source.write_bytes(data)
            tool = Path(__file__).resolve().parents[1] / "examples/qwen3_int8/prepare_hardware_float_package.py"
            result = subprocess.run([sys.executable, str(tool), "--package", str(source),
                                     "--output", str(destination), "--max-context-tokens", "128"],
                                    capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            expanded = destination.read_bytes()
            self.assertEqual(struct.unpack_from("<I", expanded, 168)[0], marker)
            self.assertEqual(expanded[384:512], data[384:512])
            self.assertEqual(struct.unpack_from("<Q", expanded, 16)[0], len(expanded))
            self.assertEqual(struct.unpack_from("<I", expanded, 96)[0], 2)
            table = struct.unpack_from("<Q", expanded, 112)[0]
            self.assertEqual(expanded[table:table + 112], data[192:304])
            self.assertEqual(expanded[table + 112:table + 184].split(b"\0")[0], b"rope.coefficients.fp32")
            self.assertTrue(report["existing_tensor_payloads_unchanged"])
            self.assertFalse(report["prefix_kv"])


if __name__ == "__main__":
    unittest.main()
