from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compiler.tvm_backend import qwen25_static_full_package as full_package
from compiler.tvm_backend import qwen25_static_numeric_soc_package as numeric


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Qwen25StaticNumericSocPackageTests(unittest.TestCase):
    def test_builds_one_position_fail_closed_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payloads = {
                "commands": b"C" * 32,
                "embedding": b"E" * 48,
                "weights": b"W" * 80,
                "parameters_kv": b"P" * 24 + bytes(3 * 16),
                "layer_checkpoints": (1).to_bytes(4, "little"),
            }
            artifacts = {}
            names = {
                "commands": "commands.bin",
                "embedding": "embedding.bin",
                "weights": "weights.bin",
                "parameters_kv": "parameters.bin",
                "layer_checkpoints": "layer-checkpoints.bin",
            }
            for name, payload in payloads.items():
                path = root / names[name]
                path.write_bytes(payload)
                artifacts[name] = {
                    "file": path.name,
                    "bytes": len(payload),
                    "sha256": _sha(path),
                }
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "format": "transformer_npu.qwen25_static_full_token_structure.v1",
                        "activation_replay": False,
                        "command_count": 2,
                        "model_layers": 1,
                        "kv_ring_file_offset": 24,
                        "artifacts": artifacts,
                    }
                ),
                encoding="utf-8",
            )
            output = root / "numeric.bin"
            cmodel_output = root / "position0.out.bin"
            cmodel_output.write_bytes((77).to_bytes(4, "little") + bytes(8))
            probe = root / "probe.bin"
            probe.write_bytes(b"PROBE123")
            with (
                mock.patch.object(numeric, "WEIGHT_WINDOW_BYTES", 64),
                mock.patch.object(numeric, "KV_CAPACITY", 3),
                mock.patch.object(numeric, "KV_TOKEN_STRIDE_BYTES", 16),
                mock.patch.object(numeric, "LAYER_COUNT", 1),
                mock.patch.object(numeric, "HIDDEN_SIZE", 4),
            ):
                result = numeric.build(
                    root, output, cmodel_output=cmodel_output,
                    expected_output_token=77, maximum_cycles=1234,
                    probe_stop_command=0, probe_l1_address=16,
                    probe_expected=probe,
                )
            self.assertFalse(result["three_turn_acceptance"])
            self.assertFalse(result["release_sampling_executable"])
            self.assertEqual(result["expected_output_token_id"], 77)
            self.assertTrue(result["layer_checkpoint_diagnostic"])
            self.assertEqual(result["layer_checkpoint_commands"], [1])
            self.assertEqual(
                result["diagnostic_probe"],
                {
                    "stop_command": 0,
                    "command_end": 1,
                    "l1_address": 16,
                    "bytes": 8,
                    "sha256": _sha(probe),
                },
            )
            raw = output.read_bytes()
            header = full_package.HEADER.unpack_from(raw)
            self.assertEqual(header[0], full_package.MAGIC)
            self.assertEqual(header[4], 1)
            self.assertEqual(header[6], 3)
            self.assertEqual(header[12], 16)
            self.assertEqual(header[16], 77)
            record = full_package.POSITION_RECORD.unpack_from(
                raw, full_package.HEADER_BYTES
            )
            self.assertEqual(record[:2], (0, 1))
            self.assertEqual(record[3:6], (2, 0, 1234))
            self.assertEqual(len(raw), result["package_bytes"])

    def test_builds_continuous_performance_package_without_debug_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payloads = {
                "commands": b"C" * 32,
                "embedding": b"E" * 48,
                "weights": b"W" * 80,
                "parameters_kv": b"P" * 24 + bytes(3 * 16),
                "layer_checkpoints": (1).to_bytes(4, "little"),
            }
            artifacts = {}
            for name, payload in payloads.items():
                path = root / f"{name}.bin"
                path.write_bytes(payload)
                artifacts[name] = {
                    "file": path.name, "bytes": len(payload), "sha256": _sha(path)
                }
            (root / "manifest.json").write_text(json.dumps({
                "format": "transformer_npu.qwen25_static_full_token_structure.v1",
                "activation_replay": False, "command_count": 2,
                "kv_ring_file_offset": 24, "artifacts": artifacts,
            }), encoding="utf-8")
            cmodel_output = root / "position0.out.bin"
            cmodel_output.write_bytes((77).to_bytes(4, "little") + bytes(8))
            output = root / "continuous.bin"
            with (
                mock.patch.object(numeric, "WEIGHT_WINDOW_BYTES", 64),
                mock.patch.object(numeric, "KV_CAPACITY", 3),
                mock.patch.object(numeric, "KV_TOKEN_STRIDE_BYTES", 16),
                mock.patch.object(numeric, "LAYER_COUNT", 1),
                mock.patch.object(numeric, "HIDDEN_SIZE", 4),
            ):
                result = numeric.build(
                    root, output, cmodel_output=cmodel_output,
                    expected_output_token=77, layer_diagnostic=False,
                )
            self.assertEqual(result["execution_mode"], "continuous")
            self.assertFalse(result["layer_checkpoint_diagnostic"])
            self.assertEqual(result["layer_checkpoint_count"], 0)
            self.assertEqual(result["layer_checkpoint_commands"], [])
            raw = output.read_bytes()
            header = full_package.HEADER.unpack_from(raw)
            self.assertEqual(raw[header[19]:header[19] + 32], payloads["commands"])

    def test_rejects_activation_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "format": "transformer_npu.qwen25_static_full_token_structure.v1",
                        "activation_replay": True,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                numeric.Qwen25StaticNumericPackageError, "activation replay"
            ):
                numeric.build(
                    root, root / "bad.bin", cmodel_output=root / "missing.bin",
                    expected_output_token=1
                )


if __name__ == "__main__":
    unittest.main()
