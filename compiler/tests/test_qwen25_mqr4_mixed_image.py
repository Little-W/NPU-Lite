from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compiler.tvm_backend import qwen25_mqr4_mixed_image as mixed


def _fixture(root: Path) -> tuple[Path, Path, dict]:
    weights = root / "weights.w4.bin"
    parameters = root / "parameters.bin"
    weight_blob = bytearray()
    linears = []
    for index in range(mixed.DECODER_LINEAR_COUNT):
        offset = len(weight_blob)
        weight_blob.extend(bytes((index & 0xFF,)) * 1024)
        linears.append({
            "name": f"model.layers.{index // 7}.linear{index % 7}",
            "k": 128,
            "n": 16,
            "group_count": 1,
            "artifact_ranges": {
                "weights": {"offset": offset, "size_bytes": 1024}
            },
        })
    linears.append({"name": "lm_head", "k": 128, "n": 32})
    segments = []
    parameter_blob = bytearray()
    for segment_index in range(2):
        weight_offset = len(weight_blob)
        parameter_offset = len(parameter_blob)
        weight_blob.extend(bytes((0xE0 + segment_index,)) * 64)
        parameter_blob.extend(bytes((0xF0 + segment_index,)) * 64)
        segments.append({
            "name": f"lm_head.segment{segment_index}",
            "linear_index": mixed.LM_HEAD_LINEAR_INDEX,
            "weight_image": {"offset": weight_offset, "size_bytes": 64},
            "parameter_image": {"offset": parameter_offset, "size_bytes": 64},
        })
    weights.write_bytes(weight_blob)
    parameters.write_bytes(parameter_blob)
    composition = {
        "composition_sha256": "c" * 64,
        "linears": linears,
        "segments": segments,
    }
    (root / "composition.json").write_text(json.dumps(composition))
    legacy = {
        "source": {
            "weights": {"file": weights.name, "size_bytes": len(weight_blob)},
            "parameters": {"file": parameters.name, "size_bytes": len(parameter_blob)},
        }
    }
    return weights, parameters, legacy


class Qwen25Mqr4MixedImageTests(unittest.TestCase):
    def test_joint_image_roundtrips_every_decoder_and_lm_head_range(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, parameters, legacy = _fixture(root)
            output = root / "out"
            with mock.patch.object(
                mixed.legacy_repack,
                "plan_repack",
                return_value=(legacy, weights, parameters),
            ):
                manifest = mixed.repack(root, output)
            self.assertEqual(len(manifest["decoder_linears"]), 168)
            self.assertEqual(len(manifest["segments"]), 2)
            self.assertEqual(
                manifest["coverage"]["packed_payload_bytes"],
                168 * 1024 + 2 * 64,
            )
            self.assertEqual(
                manifest["coverage"]["packed_parameter_payload_bytes"],
                2 * 64,
            )
            self.assertLessEqual(manifest["shared_image"]["window_count"], 16)
            placements = [
                record["weight"]["weight_window"]
                for record in manifest["decoder_linears"] + manifest["segments"]
            ]
            self.assertEqual(placements, sorted(placements))
            self.assertEqual(
                sum(current != previous for previous, current in
                    zip(placements, placements[1:])),
                manifest["shared_image"]["window_count"] - 1,
            )
            for record in manifest["decoder_linears"] + manifest["segments"]:
                placement = record["weight"]
                self.assertEqual(
                    placement["image_offset"] // mixed.WINDOW_BYTES,
                    placement["weight_window"],
                )
                self.assertLessEqual(
                    placement["byte_offset"] + placement["size_bytes"],
                    mixed.WINDOW_BYTES,
                )
            for record in manifest["segments"]:
                placement = record["parameter"]
                self.assertEqual(placement["base_select"], "kv")
                self.assertEqual(
                    placement["image_offset"] // mixed.WINDOW_BYTES,
                    placement["kv_window"],
                )
                self.assertLessEqual(
                    placement["byte_offset"] + placement["size_bytes"],
                    mixed.WINDOW_BYTES,
                )

    def test_lm_head_parameters_start_after_static_parameter_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, parameters, legacy = _fixture(root)
            output = root / "out"
            prefix = mixed.WINDOW_BYTES - 64
            with mock.patch.object(
                mixed.legacy_repack,
                "plan_repack",
                return_value=(legacy, weights, parameters),
            ):
                manifest = mixed.repack(
                    root, output, parameter_base_offset=prefix
                )
            first, second = manifest["segments"]
            self.assertEqual(first["parameter"]["image_offset"], prefix)
            self.assertEqual(first["parameter"]["kv_window"], 0)
            self.assertEqual(second["parameter"]["image_offset"], mixed.WINDOW_BYTES)
            self.assertEqual(second["parameter"]["kv_window"], 1)

    def test_verifier_rejects_modified_physical_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, parameters, legacy = _fixture(root)
            output = root / "out"
            with mock.patch.object(
                mixed.legacy_repack,
                "plan_repack",
                return_value=(legacy, weights, parameters),
            ):
                mixed.repack(root, output)
                path = output / mixed.MANIFEST_NAME
                manifest = json.loads(path.read_text())
                manifest["decoder_linears"][0]["weight"]["byte_offset"] += 64
                manifest.pop("manifest_sha256")
                manifest["manifest_sha256"] = mixed._sha256(
                    mixed._canonical_bytes(manifest)
                )
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(
                    mixed.Qwen25Mqr4MixedImageError,
                    "target placement",
                ):
                    mixed.verify(root, output)


if __name__ == "__main__":
    unittest.main()
