"""Binary audits for the executable single-Linear MQR4-v2 SoC image."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compiler.traditional.npu_model_compiler import pack_direct_panel_b_values
from compiler.tvm_backend.awq_w4a8_lowering import (
    AwqGemmWeights,
    pack_mqr4_v3_tiled_profiles,
)
from compiler.tvm_backend.qwen25_awq_compositor import FORMAT as COMPOSITION_FORMAT
from compiler.tvm_backend import qwen25_mqr4_v2_soc_package as package
from compiler.tvm_backend.qwen25_mqr4_v2_linear_graph import L1_LAYOUT


def _payload(command: bytes) -> tuple[int, int]:
    low, high = struct.unpack("<QQ", command)
    return low | ((high & 0xFFFF) << 64), (high >> 58) & 0x3F


def _aref(value: int) -> tuple[int, int, int]:
    return ((value >> 27) & 1, (value >> 24) & 7, value & 0xFFFFFF)


def _tile_major(weights: AwqGemmWeights) -> bytes:
    result = bytearray()
    signed = weights.signed_codes
    for column in range(0, weights.n, 16):
        columns = min(16, weights.n - column)
        for group in range(weights.group_count):
            first = group * 128
            values = np.ascontiguousarray(
                signed[first:first + 128, column:column + columns], dtype=np.int8
            )
            result.extend(pack_direct_panel_b_values(
                values.reshape(-1).tolist(), 128, columns, "int4", "int8"
            ))
    return bytes(result)


class Qwen25Mqr4V2SocPackageTests(unittest.TestCase):
    def _fixture(self, root: Path, *, biased: bool = False):
        k, n = 256, 17
        codes = (np.arange(k * n, dtype=np.uint32).reshape(k, n) % 16).astype(np.uint8)
        zero = np.array([[8] * n, [7] * n], dtype=np.uint8)
        scales = np.array([
            [0.001 + column * 0.00001 for column in range(n)],
            [0.002 + column * 0.00001 for column in range(n)],
        ], dtype=np.float32)
        weights = AwqGemmWeights(codes, zero, scales, 128)
        panel = _tile_major(weights)
        (root / "weights.w4.bin").write_bytes(panel)
        linear = {
            "name": "model.layers.0.self_attn.o_proj", "k": k, "n": n,
            "group_size": 128, "group_count": 2, "has_bias": biased,
            "artifact_ranges": {
                "weights": {"offset": 0, "size_bytes": len(panel)}
            },
        }
        manifest = {
            "format": COMPOSITION_FORMAT,
            "linears": [linear],
            "artifacts": {"weights": {
                "file": "weights.w4.bin", "size_bytes": len(panel),
                "sha256": hashlib.sha256(panel).hexdigest(),
            }},
        }
        (root / "composition.json").write_text(json.dumps(manifest), encoding="utf-8")
        source = np.linspace(-1.0, 1.0, k, dtype=np.float32)
        return weights, source, panel

    def test_final_binary_relocates_descriptors_and_binds_real_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, source, panel = self._fixture(root)
            output = root / "linear.q25m4s1"
            base = 0x8200_0000
            manifest = package.build_composition_linear_soc_package(
                root, "model.layers.0.self_attn.o_proj", weights, source,
                output, ddr_base=base, clipping_ratio=0.98,
            )
            raw = output.read_bytes()
            header = package.decode_header(raw)
            self.assertEqual(header["total_bytes"], len(raw))
            self.assertEqual(header["ddr_base"], base)
            self.assertFalse(manifest["q25ful1_execution_capability"])

            command_start = header["command_offset"]
            command_stop = command_start + header["command_bytes"]
            commands = [
                raw[offset:offset + 16]
                for offset in range(command_start, command_stop, 16)
            ]
            decoded = [_payload(command) for command in commands]
            external = [(payload, opcode) for payload, opcode in decoded
                        if opcode in (48, 50)]
            self.assertEqual(len(external), header["descriptor_count"])
            descriptor_first = base + header["descriptor_offset"]
            descriptor_stop = descriptor_first + header["descriptor_bytes"]
            pointers = [pointer for pointer, _opcode in external]
            self.assertEqual(
                pointers,
                list(range(descriptor_first, descriptor_stop, 256)),
            )
            self.assertTrue(all(pointer < (1 << 40) for pointer in pointers))
            self.assertEqual(external[0][1], 50)
            self.assertTrue(all(opcode == 48 for _pointer, opcode in external[1:]))

            descriptors = [
                raw[pointer - base:pointer - base + 256] for pointer in pointers
            ]
            self.assertEqual(descriptors[0][0:4], bytes((1, 4, 0, 1)))
            self.assertEqual(struct.unpack_from("<I", descriptors[0], 0x38)[0], 0x11046)
            self.assertEqual(struct.unpack_from("<Q", descriptors[0], 0x08)[0],
                             L1_LAYOUT["source"])
            self.assertEqual(struct.unpack_from("<Q", descriptors[0], 0x20)[0],
                             L1_LAYOUT["codes"])
            for descriptor in descriptors[1:]:
                self.assertEqual(descriptor[0:4], bytes((3, 2, 0, 1)))
                self.assertEqual(struct.unpack_from("<Q", descriptor, 0x08)[0],
                                 L1_LAYOUT["source"])
                self.assertEqual(struct.unpack_from("<Q", descriptor, 0x20)[0],
                                 L1_LAYOUT["output"])
                self.assertNotEqual(struct.unpack_from("<I", descriptor, 0x5C)[0], 0)
                self.assertEqual(struct.unpack_from("<Q", descriptor, 0xB8)[0],
                                 L1_LAYOUT["state"])
                self.assertEqual(struct.unpack_from("<Q", descriptor, 0xC8)[0],
                                 L1_LAYOUT["summary"])

            self.assertEqual(
                raw[header["source_offset"]:header["source_offset"] + header["source_bytes"]],
                source.astype("<f4").tobytes(),
            )
            self.assertEqual(
                raw[header["weight_offset"]:header["weight_offset"] + header["weight_bytes"]],
                panel,
            )
            expected_profile, _ = pack_mqr4_v3_tiled_profiles(
                weights.scales, weights.signed_zero_points
            )
            work = header["work_offset"]
            profile_record = manifest["work_layout"]["profile"]
            self.assertEqual(
                raw[work + profile_record["offset"]:
                    work + profile_record["offset"] + profile_record["bytes"]],
                expected_profile,
            )
            state_record = manifest["work_layout"]["state"]
            state = raw[work + state_record["offset"]:
                        work + state_record["offset"] + state_record["bytes"]]
            self.assertEqual(struct.unpack_from("<II", state), (0x5354344D, 2))
            self.assertAlmostEqual(struct.unpack_from("<f", state, 20)[0], 0.98, places=6)
            self.assertEqual(
                manifest["work_layout"]["wide_spill"]["bytes"],
                weights.n * 8,
            )

            # The binary commands, rather than manifest claims, prove both
            # nonlinear edges: source DDR -> FP32 L1 before DYNAMIC_A8, and
            # dynamic INT16/output-scale L1 -> two DDR destinations after FINAL.
            dma = [(payload, opcode) for payload, opcode in decoded if opcode == 5]
            self.assertTrue(dma)
            first_payload = dma[0][0]
            self.assertEqual(_aref((first_payload >> 52) & ((1 << 28) - 1)),
                             (1, package.SELECTORS["source"], 0))
            self.assertEqual(_aref((first_payload >> 24) & ((1 << 28) - 1)),
                             (0, 0, L1_LAYOUT["source"]))
            destination_arefs = [
                _aref((payload >> 24) & ((1 << 28) - 1)) for payload, _ in dma
            ]
            self.assertIn((1, package.SELECTORS["output"], 0), destination_arefs)
            scale_offset = manifest["work_layout"]["output_scale_fp32"]["offset"]
            self.assertIn(
                (1, package.SELECTORS["work"], scale_offset), destination_arefs
            )
            golden = manifest["sections"]["cpu_golden"]
            golden_output, golden_scale = package._mqr4_cpu_golden(
                weights, source, 0.98
            )
            self.assertEqual(
                raw[golden["offset"]:golden["offset"] + golden["bytes"]],
                golden_output + golden_scale,
            )
            self.assertEqual(golden["offset"],
                             (command_stop + 63) & ~63)

    def test_rejects_bias_until_post_final_complex_add_is_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, source, _panel = self._fixture(root, biased=True)
            with self.assertRaisesRegex(
                package.Qwen25Mqr4V2SocPackageError, "post-FINAL Complex bias add"
            ):
                package.build_composition_linear_soc_package(
                    root, "model.layers.0.self_attn.o_proj", weights, source,
                    root / "bad.bin", ddr_base=0x8200_0000,
                )

    def test_rejects_w4_panel_that_does_not_match_checkpoint_codes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, source, panel = self._fixture(root)
            damaged = bytearray(panel)
            damaged[3] ^= 1
            (root / "weights.w4.bin").write_bytes(damaged)
            document = json.loads((root / "composition.json").read_text())
            document["artifacts"]["weights"]["sha256"] = hashlib.sha256(damaged).hexdigest()
            (root / "composition.json").write_text(json.dumps(document))
            with self.assertRaisesRegex(
                package.Qwen25Mqr4V2SocPackageError, "differs from the selected AWQ"
            ):
                package.build_composition_linear_soc_package(
                    root, "model.layers.0.self_attn.o_proj", weights, source,
                    root / "bad.bin", ddr_base=0x8200_0000,
                )


if __name__ == "__main__":
    unittest.main()
