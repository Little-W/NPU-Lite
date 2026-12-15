"""Tests for the fixed-size Q25FUL2 context record and package builder."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend import qwen25_reusable_context_abi as abi
from compiler.tvm_backend import qwen25_static_full_package as package


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class Qwen25ReusableContextTests(unittest.TestCase):
    def test_descriptor_is_fixed_size_and_round_trips(self) -> None:
        descriptor = abi.for_context(
            32767, 32768, command_offset=512, command_count=4,
            max_cycles=10_000_000,
        )
        encoded = descriptor.pack()
        self.assertEqual(len(encoded), abi.DESCRIPTOR_BYTES)
        self.assertEqual(abi.unpack(encoded), descriptor)
        self.assertEqual(descriptor.valid_tokens, 32768)
        self.assertEqual(descriptor.kv_write_slot, 32767)
        self.assertEqual(descriptor.chunk_count, 256)

    def test_reusable_descriptor_describes_full_ring_template(self) -> None:
        descriptor = abi.for_reusable_capacity(
            32768, command_offset=512, command_count=4,
            max_cycles=10_000_000,
        )
        self.assertEqual(descriptor.absolute_position, 0)
        self.assertEqual(descriptor.valid_tokens, 1)
        self.assertEqual(descriptor.chunk_first, 0)
        self.assertEqual(descriptor.chunk_tokens, 128)
        self.assertEqual(descriptor.chunk_count, 256)

    def test_descriptor_carries_prevalidated_contract_counts(self) -> None:
        descriptor = abi.for_reusable_capacity(
            32768, command_offset=512, command_count=100,
            max_cycles=10_000_000, context_patch_count=12,
            online_softmax_pv_count=12,
        )
        self.assertEqual(abi.unpack(descriptor.pack()), descriptor)
        self.assertEqual(descriptor.context_patch_count, 12)
        self.assertEqual(descriptor.online_softmax_pv_count, 12)

    def test_descriptor_rejects_partial_contract_counts(self) -> None:
        with self.assertRaisesRegex(abi.ReusableContextAbiError, "both be zero"):
            abi.for_reusable_capacity(
                128, command_offset=512, command_count=4,
                context_patch_count=1,
            )

    def test_descriptor_rejects_wrong_ring_fields(self) -> None:
        descriptor = abi.for_context(0, 128, command_offset=512, command_count=1)
        raw = bytearray(descriptor.pack())
        raw[32:36] = (1).to_bytes(4, "little")
        with self.assertRaisesRegex(abi.ReusableContextAbiError, "kv_write_slot"):
            abi.unpack(bytes(raw))

    def test_builder_emits_reusable_header_and_shared_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            patch_low = (
                package.CONTEXT_PATCH_MAGIC
                | (15 << 32)
                | ((1 << 22) - 128 & 0xFF) << 40
                | (512 << 48)
            )
            patch_high = (
                (package.CONTEXT_META_FIELD << 58)
                | (0x02 << 16)
                | (((1 << 22) - 128) >> 8) << 2
            )
            online_high = package.ONLINE_SOFTMAX_PV_FIELD << 58
            command = struct.pack("<QQQQ", patch_low, patch_high, 0, online_high)
            (root / "command.bin").write_bytes(command)
            payloads = {
                "embedding": b"E" * 64,
                "weights": b"W" * 96,
                "constants": b"C" * 64,
                "tokenizer": b"T" * 32,
                "initial_kv": bytes(4 * 12288),
            }
            shared: dict[str, dict[str, object]] = {}
            for name, payload in payloads.items():
                (root / f"{name}.bin").write_bytes(payload)
                shared[name] = {
                    "file": f"{name}.bin",
                    "bytes": len(payload),
                    "sha256": digest(payload),
                }
            output = root / "q25ful2.bin"
            result = package.build_reusable_context_package(
                root / "command.bin", output, command_count=2,
                capacity_tokens=4, shared_artifacts=shared,
                scalar_interface={
                    "input_token_l1": 0,
                    "output_token_l1": package.REUSABLE_OUTPUT_TOKEN_L1,
                },
                max_cycles=99,
            )
            self.assertTrue(result["reusable_context"])
            self.assertEqual(result["context_capacity_tokens"], 4)
            raw = output.read_bytes()
            header = package.HEADER.unpack_from(raw)
            self.assertEqual(header[0], package.REUSABLE_MAGIC)
            self.assertEqual(header[1], package.REUSABLE_VERSION)
            self.assertEqual(header[15], package.FLAG_REUSABLE_CONTEXT |
                             package.FLAG_KV_RING | package.FLAG_ONLINE_SOFTMAX_PV)
            descriptor_offset = header[18]
            descriptor = abi.unpack(raw[descriptor_offset:descriptor_offset + 256])
            self.assertEqual(descriptor.command_count, 2)
            self.assertEqual(descriptor.context_patch_count, 1)
            self.assertEqual(descriptor.online_softmax_pv_count, 1)
            self.assertEqual(descriptor.max_cycles, 99)
            self.assertEqual(descriptor.chunk_count, 1)
            self.assertEqual(result["command_contract"]["context_patch_count"], 1)
            self.assertEqual(result["command_contract"]["online_softmax_pv_count"], 1)
            # Q25FUL2 selector 5 is rooted at constants; the KV ring must be
            # aligned in that relative address space, even when the package
            # section itself is not 16 MiB aligned.
            constants_offset = header[22]
            initial_kv_offset = header[24]
            self.assertEqual(
                (initial_kv_offset - constants_offset) % package.GADDR_WINDOW_BYTES,
                0,
            )
            self.assertEqual(len(raw), result["package_bytes"])

    def test_builder_rejects_non_reusable_command_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "command.bin").write_bytes(b"\0" * 16)
            shared: dict[str, dict[str, object]] = {}
            for name, payload in {
                "embedding": b"E",
                "weights": b"W",
                "constants": b"C",
                "tokenizer": b"T",
                "initial_kv": bytes(12288),
            }.items():
                (root / f"{name}.bin").write_bytes(payload)
                shared[name] = {
                    "file": f"{name}.bin", "bytes": len(payload),
                    "sha256": digest(payload),
                }
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "no CONTEXT_PATCH"):
                package.build_reusable_context_package(
                    root / "command.bin", root / "bad.bin", command_count=1,
                    capacity_tokens=1, shared_artifacts=shared,
                    scalar_interface={
                        "input_token_l1": 0,
                        "output_token_l1": package.REUSABLE_OUTPUT_TOKEN_L1,
                    },
                )

    def test_builder_rejects_nonzero_initial_kv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            patch_low = package.CONTEXT_PATCH_MAGIC | (15 << 32) | (512 << 48)
            patch_high = (package.CONTEXT_META_FIELD << 58) | (0x02 << 16)
            online_high = package.ONLINE_SOFTMAX_PV_FIELD << 58
            (root / "command.bin").write_bytes(
                struct.pack("<QQQQ", patch_low, patch_high, 0, online_high)
            )
            shared: dict[str, dict[str, object]] = {}
            for name, payload in {
                "embedding": b"E",
                "weights": b"W",
                "constants": b"C",
                "tokenizer": b"T",
                "initial_kv": b"\1" + bytes(4 * 12288 - 1),
            }.items():
                (root / f"{name}.bin").write_bytes(payload)
                shared[name] = {
                    "file": f"{name}.bin", "bytes": len(payload),
                    "sha256": digest(payload),
                }
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "initial_kv must be zero-filled"):
                package.build_reusable_context_package(
                    root / "command.bin", root / "bad.bin", command_count=2,
                    capacity_tokens=4, shared_artifacts=shared,
                    scalar_interface={
                        "input_token_l1": 0,
                        "output_token_l1": package.REUSABLE_OUTPUT_TOKEN_L1,
                    },
                )


if __name__ == "__main__":
    unittest.main()
