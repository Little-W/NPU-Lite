from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compiler.tvm_backend import qwen25_static_full_package as full_package
from compiler.tvm_backend import qwen25_static_numeric_soc_package as numeric


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Qwen25StaticNumericSocPackageTests(unittest.TestCase):
    def test_mixed_weight_image_uses_all_of_selector_two(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mixed_root = root / "mixed-weight-image"
            mixed_root.mkdir()
            embedding = b"E" * 48
            weights = b"W" * 48
            parameter_bytes = 24
            kv_bytes = 3 * 16
            payloads = {
                "commands": b"C" * 16,
                "embedding": embedding,
                "weights": weights,
                "parameters_kv": b"P" * parameter_bytes + bytes(kv_bytes),
                "layer_checkpoints": (0).to_bytes(4, "little"),
            }
            artifacts = {}
            for name, payload in payloads.items():
                path = (
                    mixed_root / "shared_weight_constants.bin"
                    if name == "weights" else root / f"{name}.bin"
                )
                path.write_bytes(payload)
                artifacts[name] = {
                    "file": str(path.relative_to(root)),
                    "bytes": len(payload),
                    "sha256": _sha(path),
                }
            weight_ref = {
                "base_select": "weight",
                "base_select_id": 2,
                "image_offset": 0,
                "size_bytes": 24,
            }
            parameter_ref = {
                "base_select": "kv",
                "base_select_id": 5,
                "image_offset": 16,
                "size_bytes": 8,
            }
            repack = {
                "format": numeric.MIXED_WEIGHT_IMAGE_FORMAT,
                "shared_image": {
                    "file": "shared_weight_constants.bin",
                    "size_bytes": len(weights),
                    "sha256": _sha(mixed_root / "shared_weight_constants.bin"),
                    "window_count": 1,
                },
                "shared_parameter_image": {
                    "file": "lm_head_mqr3_parameters.bin",
                    "base_offset": 16,
                    "end_offset": 24,
                    "size_bytes": 8,
                    "sha256": hashlib.sha256(b"P" * 8).hexdigest(),
                },
                "coverage": {
                    "decoder_linear_count": 1,
                    "lm_head_segment_count": 1,
                    "packed_payload_bytes": 32,
                    "packed_padding_bytes": 16,
                    "packed_parameter_payload_bytes": 8,
                    "packed_parameter_padding_bytes": 0,
                },
                "decoder_linears": [{"weight": weight_ref}],
                "segments": [{"weight": weight_ref, "parameter": parameter_ref}],
            }
            repack_path = mixed_root / "window_repack.json"
            repack_path.write_text(json.dumps(repack), encoding="utf-8")
            source_manifest = {
                "format": "transformer_npu.qwen25_static_full_token_structure.v1",
                "activation_replay": False,
                "command_count": 1,
                "kv_ring_file_offset": parameter_bytes,
                "mixed_weight_window_count": 1,
                "weight_window_repack_manifest": str(repack_path.relative_to(root)),
                "mixed_lm_head_parameter_base_offset": 16,
                "mixed_lm_head_parameter_bytes": 8,
                "artifacts": artifacts,
            }
            (root / "manifest.json").write_text(
                json.dumps(source_manifest), encoding="utf-8"
            )
            cmodel_output = root / "position0.out.bin"
            cmodel_output.write_bytes((77).to_bytes(4, "little") + bytes(8))
            output = root / "linked.bin"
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

            raw = output.read_bytes()
            header = full_package.HEADER.unpack_from(raw)
            weights_offset, constants_offset, tokenizer_offset = header[21:24]
            self.assertEqual(
                raw[weights_offset:weights_offset + len(weights)], weights
            )
            self.assertEqual(constants_offset,
                             full_package._align(weights_offset + len(weights)))
            self.assertEqual(tokenizer_offset,
                             constants_offset + numeric.EMPTY_CONSTANTS_BYTES)
            self.assertEqual(
                raw[constants_offset:tokenizer_offset],
                bytes(numeric.EMPTY_CONSTANTS_BYTES),
            )
            layout = result["weight_image_layout"]
            self.assertEqual(
                layout["layout"],
                "mixed_mqr4_selector2_weight_selector5_parameters",
            )
            self.assertEqual(layout["selector2_bytes"], len(weights))
            self.assertEqual(layout["selector5_parameter_base"], 16)
            self.assertEqual(layout["selector5_parameter_bytes"], 8)
            self.assertEqual(layout["selector3_placeholder_bytes"],
                             numeric.EMPTY_CONSTANTS_BYTES)

    def test_final_link_relocates_mqr4_pointer_into_tokenizer_section(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            embedding = b"E" * 48
            weights = b"W" * 80
            parameter_bytes = 256
            kv_bytes = 3 * 16
            source_parameter_base = full_package._align(
                full_package._align(len(embedding)) + len(weights)
            )
            source_command = struct.pack(
                "<QQ",
                source_parameter_base,
                (50 << 58) | (2 << 16),
            )
            payloads = {
                "commands": source_command,
                "embedding": embedding,
                "weights": weights,
                "parameters_kv": bytes(parameter_bytes + kv_bytes),
                "layer_checkpoints": (0).to_bytes(4, "little"),
            }
            artifacts = {}
            for name, payload in payloads.items():
                path = root / f"{name}.bin"
                path.write_bytes(payload)
                artifacts[name] = {
                    "file": path.name,
                    "bytes": len(payload),
                    "sha256": _sha(path),
                }
            manifest = {
                "format": "transformer_npu.qwen25_static_full_token_structure.v1",
                "activation_replay": False,
                "command_count": 1,
                "kv_ring_file_offset": parameter_bytes,
                "artifacts": artifacts,
                "main_graph_mqr4_v2": {
                    "enabled": True,
                    "linear_count": 1,
                    "descriptor_pointer_layout": "cmodel_full_token_physical",
                    "soc_descriptor_relocation_required": True,
                    "linears": [{
                        "name": "q_proj",
                        "descriptor_parameter_offset": 0,
                        "descriptor_bytes": 256,
                    }],
                },
            }
            (root / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            cmodel_output = root / "position0.out.bin"
            cmodel_output.write_bytes((77).to_bytes(4, "little") + bytes(8))
            output = root / "linked.bin"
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

            raw = output.read_bytes()
            header = full_package.HEADER.unpack_from(raw)
            commands_offset = header[19]
            tokenizer_offset = header[23]
            target_pointer = numeric.SOC_DDR_BASE + tokenizer_offset
            linked_command = raw[commands_offset:commands_offset + 16]
            self.assertEqual(
                struct.unpack_from("<Q", linked_command)[0], target_pointer
            )
            self.assertEqual(linked_command[8:], source_command[8:])
            relocation_record = result["mqr4_external_descriptor_relocation"]
            self.assertEqual(relocation_record["relocated_commands"], 1)
            self.assertEqual(relocation_record["source_parameter_base"],
                             source_parameter_base)
            self.assertEqual(relocation_record["source_parameter_bytes"],
                             parameter_bytes)
            self.assertEqual(relocation_record["target_parameter_base"],
                             target_pointer)
            self.assertEqual(relocation_record["target_parameter_bytes"],
                             parameter_bytes)
            self.assertGreaterEqual(target_pointer,
                                    relocation_record["package_axi_guard_base"])
            self.assertLessEqual(
                target_pointer + parameter_bytes,
                relocation_record["package_axi_guard_end"],
            )
            self.assertEqual(
                relocation_record["source_command_sha256"],
                hashlib.sha256(source_command).hexdigest(),
            )
            self.assertEqual(
                relocation_record["linked_command_sha256"],
                hashlib.sha256(linked_command).hexdigest(),
            )
            record = full_package.POSITION_RECORD.unpack_from(
                raw, full_package.HEADER_BYTES
            )
            self.assertEqual(record[-1], hashlib.sha256(linked_command).digest())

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
                    # Post-checkpoint probes are required to bisect a later
                    # layer without rebuilding a special firmware image.
                    probe_stop_command=1, probe_l1_address=16,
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
                    "stop_command": 1,
                    "command_end": 2,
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
