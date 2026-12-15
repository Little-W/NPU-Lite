"""Fail-closed tests for the Qwen2.5 full-token SoC package boundary."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import qwen25_static_full_package as package


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class Qwen25StaticFullPackageTests(unittest.TestCase):
    def test_fixed_context_loop_metadata_is_bounded_and_validated(self) -> None:
        begin_low = (
            package.CONTEXT_LOOP_MAGIC | (7 << 32) | (2 << 48)
        )
        begin_high = (
            (package.CONTEXT_META_FIELD << 58)
            | (package.CONTEXT_LOOP_BEGIN_MARKER << 16)
        )
        patch_low = package.CONTEXT_PATCH_MAGIC | (0x80 << 32)
        patch_high = (
            (package.CONTEXT_META_FIELD << 58)
            | (package.CONTEXT_PATCH_MARKER << 16) | 2
        )
        online_low = 127 | (127 << 19)
        online_high = (
            (package.ONLINE_SOFTMAX_PV_FIELD << 58)
            | (package.INT16_DTYPE_CODE << 16)
        )
        end_low = package.CONTEXT_LOOP_MAGIC
        end_high = (
            (package.CONTEXT_META_FIELD << 58)
            | (package.CONTEXT_LOOP_END_MARKER << 16)
        )
        image = b"".join(
            struct.pack("<QQ", low, high) for low, high in (
                (begin_low, begin_high), (patch_low, patch_high),
                (online_low, online_high), (end_low, end_high),
            )
        )
        contract = package.validate_reusable_command_image(image)
        self.assertEqual(contract["context_loop_count"], 1)
        self.assertEqual(contract["context_patch_count"], 1)

    def _fixture(self, root: Path, count: int = 4) -> list[Path]:
        shared_payloads = {
            "embedding": b"E" * 80,
            "weights": b"W" * 96,
            "constants": b"C" * 64,
            "tokenizer": b"T" * 72,
            # 3 slots * (24 layers * K/V * 2 heads * 64 dims * int16).
            "initial_kv": bytes(3 * 12288),
        }
        shared = {}
        for name, payload in shared_payloads.items():
            filename = f"{name}.bin"
            (root / filename).write_bytes(payload)
            shared[name] = {
                "file": filename,
                "bytes": len(payload),
                "sha256": _sha(payload),
            }
        variants = []
        for position in range(count):
            command = bytes([position + 1]) * 32
            command_name = f"position-{position}.cmd128"
            (root / command_name).write_bytes(command)
            valid = min(position + 1, 3)
            document = {
                "format": package.TOKEN_ARTIFACT_FORMAT,
                "whole_token_executable": True,
                "npu_updates_kv": True,
                "npu_topk": True,
                "position_specialized": True,
                "activation_replay": False,
                "oracle_activation_input": False,
                "runtime_cpu_tensor_math": False,
                "runtime_cpu_float_math": False,
                "runtime_cpu_large_tensor_bytes_per_token": 0,
                "runtime_cpu_scalar_bytes_per_token": 8,
                "npu_operator_coverage": sorted(package.REQUIRED_NPU_OPERATORS),
                "generation_policy": dict(package.OFFICIAL_SAMPLING_POLICY),
                "position": position,
                "valid_tokens": valid,
                "max_cycles": 49_999_999,
                "command_count": 2,
                "command": {
                    "file": command_name,
                    "bytes": len(command),
                    "sha256": _sha(command),
                },
                "model": {
                    "name": "Qwen2.5-0.5B-Instruct-AWQ",
                    "vocabulary": 151936,
                    "hidden_size": 896,
                    "layers": 24,
                    "attention_heads": 14,
                    "kv_heads": 2,
                    "head_dim": 64,
                },
                "scalar_interface": {
                    "input_token_l1": 0,
                    "output_token_l1": 0x17FC0,
                },
                "global_address_selectors": dict(package.GLOBAL_ADDRESS_SELECTORS),
                "kv_ring": {
                    "capacity_tokens": 3,
                    "element_bytes": 2,
                    "token_stride_bytes": 12288,
                    "layout": "token-layer-kv-head-dimension",
                    "write_slot": position % 3,
                    "logical_first_position": position + 1 - valid,
                },
                "shared_artifacts": shared,
            }
            path = root / f"position-{position}.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            variants.append(path)
        return variants

    def _reusable_fixture(self, root: Path) -> tuple[Path, dict[str, dict[str, object]]]:
        """Build the smallest valid Q25FUL2 graph and shared artifacts."""
        magic = package.CONTEXT_PATCH_MAGIC
        patch_low = magic | (128 << 48)
        patch_high = (package.CONTEXT_META_FIELD << 58) | (2 << 16)
        online_low = 1
        online_high = (package.ONLINE_SOFTMAX_PV_FIELD << 58) | (package.INT16_DTYPE_CODE << 16)
        command_path = root / "reusable.cmd128"
        command_path.write_bytes(struct.pack("<QQQQ", patch_low, patch_high,
                                             online_low, online_high))

        shared = {}
        payloads = {
            "embedding": b"E" * 16,
            "weights": b"W" * 16,
            "constants": b"C" * 16,
            "tokenizer": b"T" * 16,
            "initial_kv": bytes(12288),
        }
        for name, payload in payloads.items():
            path = root / f"{name}.bin"
            path.write_bytes(payload)
            shared[name] = {
                "file": path.name,
                "bytes": len(payload),
                "sha256": _sha(payload),
            }
        return command_path, shared

    def test_builds_wrapped_bounded_full_graph_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variants = self._fixture(root)
            output = root / "qwen25-full.bin"
            result = package.build_static_full_package(variants, output)

            self.assertEqual(result["format"], package.FORMAT)
            self.assertFalse(result["staged_activation_replay"])
            self.assertEqual(result["bounded_position_range"], {"first": 0, "last": 3})
            self.assertEqual(result["context_capacity_tokens"], 3)
            self.assertEqual(result["position_program_count"], 4)
            self.assertEqual(result["execution_context_limit_tokens"], 3)
            self.assertEqual([row["kv_write_slot"] for row in result["positions"]], [0, 1, 2, 0])
            self.assertEqual(result["runtime"]["cpu_large_tensor_bytes_per_token"], 0)
            raw = output.read_bytes()
            header = package.HEADER.unpack_from(raw)
            self.assertEqual(header[0], package.MAGIC)
            self.assertEqual(header[1], package.VERSION)
            self.assertEqual(header[4], 4)
            self.assertEqual(header[15],
                             package.FLAG_POSITION_SPECIALIZED | package.FLAG_KV_RING)
            first = package.POSITION_RECORD.unpack_from(raw, package.HEADER_BYTES)
            last = package.POSITION_RECORD.unpack_from(
                raw, package.HEADER_BYTES + 3 * package.POSITION_RECORD_BYTES
            )
            self.assertEqual((first[0], first[1], first[4]), (0, 1, 0))
            self.assertEqual((last[0], last[1], last[4]), (3, 3, 0))
            self.assertEqual(len(first[6]), 32)
            self.assertEqual(len(raw), result["package_bytes"])
            # The final package carries only its real position commands.  A
            # sidecar diagnostic must neither alter these opcode fields nor
            # set an unverified MQR4/Dynamic-A8 package flag.
            opcodes = []
            for row in result["positions"]:
                for index in range(row["command_count"]):
                    offset = row["offset"] + index * 16
                    high = struct.unpack_from("<Q", raw, offset + 8)[0]
                    opcodes.append((high >> 58) & 0x3F)
            self.assertNotIn(48, opcodes)
            self.assertNotIn(50, opcodes)
            self.assertEqual(header[15] & ~0x3, 0)

    def test_reusable_default_output_matches_streaming_argmax(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command_path, shared = self._reusable_fixture(root)
            output = root / "qwen25-reusable.bin"
            result = package.build_reusable_context_package(
                command_path, output, command_count=2, capacity_tokens=1,
                shared_artifacts=shared,
                scalar_interface={
                    "input_token_l1": 0xFFFF0,
                    "output_token_l1": package.REUSABLE_OUTPUT_TOKEN_L1,
                },
                max_cycles=100,
            )
            raw = output.read_bytes()
            header = package.HEADER.unpack_from(raw)
            self.assertEqual(header[13], 0xFFFF0)
            self.assertEqual(header[14], package.REUSABLE_OUTPUT_TOKEN_L1)
            self.assertEqual(result["scalar_interface"]["input_token_l1"], 0xFFFF0)
            self.assertEqual(result["scalar_interface"]["output_token_l1"],
                             package.REUSABLE_OUTPUT_TOKEN_L1)

    def test_rejects_aref_patch_separated_from_target_by_rearm(self) -> None:
        patch_low = package.CONTEXT_PATCH_MAGIC | (128 << 48)
        patch_high = (
            (package.CONTEXT_META_FIELD << 58)
            | (package.CONTEXT_PATCH_MARKER << 16)
        )
        event_rearm_low = 0
        event_rearm_high = 52 << 58
        image = struct.pack(
            "<QQQQ", patch_low, patch_high,
            event_rearm_low, event_rearm_high,
        )
        with self.assertRaisesRegex(
            package.Qwen25StaticFullPackageError,
            "must directly precede an address-bearing command",
        ):
            package.validate_reusable_command_image(image)

    def test_rejects_staged_activation_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variants = self._fixture(root, 1)
            document = json.loads(variants[0].read_text(encoding="utf-8"))
            document["activation_replay"] = True
            variants[0].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "forbidden activation_replay"):
                package.build_static_full_package(variants, root / "bad.bin")

    def test_rejects_unverified_mqr4_v2_capability_claim(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variants = self._fixture(root, 1)
            document = json.loads(variants[0].read_text(encoding="utf-8"))
            document["execution_capabilities"] = {
                "contract": "qwen25.mqr4_v2.dynamic_a8.tile_local.v1"
            }
            variants[0].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "unverified MQR4 v2"):
                package.build_static_full_package(variants, root / "bad.bin")

    def test_rejects_missing_npu_operator_and_bad_kv_slot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variants = self._fixture(root, 2)
            document = json.loads(variants[0].read_text(encoding="utf-8"))
            document["npu_operator_coverage"].remove("softmax")
            variants[0].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "lacks required NPU operators: softmax"):
                package.build_static_full_package(variants, root / "bad.bin")

    def test_rejects_argmax_only_or_changed_sampling_policy(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variants = self._fixture(root, 1)
            document = json.loads(variants[0].read_text(encoding="utf-8"))
            document["npu_topk"] = False
            variants[0].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "npu_topk must be true"):
                package.build_static_full_package(variants, root / "bad.bin")

            variants = self._fixture(root, 1)
            document = json.loads(variants[0].read_text(encoding="utf-8"))
            document["generation_policy"]["top_k"] = 1
            variants[0].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "official Qwen2.5 sampling policy"):
                package.build_static_full_package(variants, root / "bad.bin")

            variants = self._fixture(root, 2)
            document = json.loads(variants[1].read_text(encoding="utf-8"))
            document["kv_ring"]["write_slot"] = 0
            variants[1].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(package.Qwen25StaticFullPackageError,
                                        "wrong KV write slot"):
                package.build_static_full_package(variants, root / "bad.bin")


if __name__ == "__main__":
    unittest.main()
