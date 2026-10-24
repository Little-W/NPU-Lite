"""Audit the final SoC command/descriptor image, not a mock prefill graph."""
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.tvm_backend.awq_w4a8_lowering import AwqGemmWeights
from compiler.tvm_backend.quantized_prefill_soc_package import build_prefill_soc_package
from compiler.tvm_backend import qwen25_mqr4_v2_soc_package as envelope


class PrefillSocPackageTests(unittest.TestCase):
    def fixture(self, rows=4, n=32):
        k = 256
        i, j = np.arange(k)[:, None], np.arange(n)[None, :]
        weights = AwqGemmWeights(
            ((i * 3 + j * 7 + (i * j) % 5) % 16).astype(np.uint8),
            np.full((2, n), 8, dtype=np.uint8),
            np.full((2, n), 0.001, dtype=np.float32), 128)
        source = np.stack([(((np.arange(k) * (r * 4 + 3) + r * 19) % 97 - 48)
                             / 47.0) * (r + 1) ** 2 for r in range(rows)])
        return weights, source

    def test_relocated_batch_and_native_probe_retain_independent_goldens(self):
        weights, source = self.fixture()
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "prefill.bin"
            manifest = build_prefill_soc_package(weights, source, path, ddr_base=0x1000000000)
            image = path.read_bytes()
            h = envelope.decode_header(image)
            self.assertEqual(h["reserved"], 4)
            self.assertEqual(h["output_bytes"], 4 * 32 * 2 + 256)
            self.assertEqual(h["total_bytes"], len(image))
            self.assertFalse(manifest["full_model_prefill"])
            self.assertEqual(manifest["traffic"]["shared_weight_profile_bytes"] * 4,
                             manifest["traffic"]["independent_weight_profile_bytes"])
            gold = envelope._align(h["command_offset"] + h["command_bytes"])
            pairs = [envelope._mqr4_cpu_golden(weights, row.astype("<f4"), 0.98)
                     for row in source]
            self.assertEqual(image[gold:gold + 256], b"".join(p[0] for p in pairs))
            self.assertEqual(image[gold + h["output_bytes"]:gold + h["output_bytes"] + 16],
                             b"".join(p[1] for p in pairs))
            self.assertNotEqual(pairs[0][1], pairs[-1][1])
            external = []
            for offset in range(h["command_offset"], h["command_offset"] + h["command_bytes"], 16):
                low, high = struct.unpack_from("<QQ", image, offset)
                opcode = high >> 58
                if opcode in (48, 50):
                    external.append(low | ((high & 0xffff) << 64))
            self.assertEqual(len(external), h["descriptor_count"])
            self.assertTrue(all(h["ddr_base"] + 256 <= ptr <
                h["ddr_base"] + h["source_offset"] for ptr in external))
            # Hash is over the image with its digest field zeroed.
            unhashed = bytearray(image)
            digest_at = envelope.HEADER.size - 32
            unhashed[digest_at:digest_at + 32] = bytes(32)
            self.assertEqual(hashlib.sha256(unhashed).digest(), h["sha256"])

    def test_all_supported_batch_counts_and_invalid_source(self):
        with tempfile.TemporaryDirectory() as work:
            for rows in (1, 2, 3, 4):
                weights, source = self.fixture(rows)
                path = Path(work) / f"rows{rows}.bin"
                m = build_prefill_soc_package(weights, source, path, ddr_base=0, native_probe=False)
                self.assertEqual(m["rows"], rows)
                self.assertLess(m["command_count"], 64)
            with self.assertRaises(ValueError):
                build_prefill_soc_package(weights, source[:1, :-1], path, ddr_base=0)
            with self.assertRaises(ValueError):
                build_prefill_soc_package(weights, source, path, ddr_base=1)


if __name__ == "__main__":
    unittest.main()
