from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compiler.tvm_backend import qwen25_mqr4_mixed_image as mixed


def _fixture(
    root: Path, *, distinct_first_decoder_tiles: bool = False,
) -> tuple[Path, Path, dict]:
    weights = root / "weights.w4.bin"
    parameters = root / "parameters.bin"
    weight_blob = bytearray()
    linears = []
    for index in range(mixed.DECODER_LINEAR_COUNT):
        offset = len(weight_blob)
        if index == 0 and distinct_first_decoder_tiles:
            # The compositor writes [tile][K-group].  Four different panels
            # make an accidental second [group][tile] permutation observable.
            for marker in (0x10, 0x11, 0x20, 0x21):
                weight_blob.extend(bytes((marker,)) * 1024)
            k, n, group_count, size = 256, 32, 2, 4096
        else:
            weight_blob.extend(bytes((index & 0xFF,)) * 1024)
            k, n, group_count, size = 128, 16, 1, 1024
        linears.append({
            "name": f"model.layers.{index // 7}.linear{index % 7}",
            "k": k,
            "n": n,
            "group_count": group_count,
            "artifact_ranges": {
                "weights": {"offset": offset, "size_bytes": size}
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
    def test_per_column_int16_profiles_survive_parameter_window_crossing(self) -> None:
        from compiler.tvm_backend.quantization_contract import (
            MatrixRequantHeader, MatrixRequantEntry, pack_matrix_ultra_compact_requant_record,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);weights,parameters,legacy=_fixture(root)
            header=MatrixRequantHeader("int16",0,0,-32768,32767,128,16,True)
            profiles=[]
            for tile in range(2):
                entries=[MatrixRequantEntry((1<<30)+(tile*16+lane)*512000,
                         31,(lane%16)-8,0) for lane in range(16)]
                profiles.append(pack_matrix_ultra_compact_requant_record(header,entries))
            parameters.write_bytes(b"".join(profiles))
            with mock.patch.object(mixed.legacy_repack,"plan_repack",return_value=(legacy,weights,parameters)):
                manifest=mixed.repack(root,root/"out",parameter_base_offset=mixed.WINDOW_BYTES-64)
                mixed.verify(root,root/"out")
            image=(root/"out"/mixed.PARAMETER_IMAGE_NAME).read_bytes()
            self.assertEqual([s["parameter"]["kv_window"] for s in manifest["segments"]],[0,1])
            for index,segment in enumerate(manifest["segments"]):
                p=segment["parameter"];start=p["payload_offset"]
                self.assertEqual(image[start:start+64],profiles[index])

    def test_decoder_source_is_already_tile_major(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights, parameters, legacy = _fixture(
                root, distinct_first_decoder_tiles=True
            )
            output = root / "out"
            with mock.patch.object(
                mixed.legacy_repack,
                "plan_repack",
                return_value=(legacy, weights, parameters),
            ):
                manifest = mixed.repack(root, output)
                mixed.verify(root, output)
            first = manifest["decoder_linears"][0]
            image = (output / mixed.IMAGE_NAME).read_bytes()
            start = first["weight"]["image_offset"]
            markers = [image[start + panel * 1024] for panel in range(4)]
            self.assertEqual(markers, [0x10, 0x11, 0x20, 0x21])
            self.assertEqual(
                first["source"]["layout"], "tile_major_group_inner_w4a8"
            )
            self.assertEqual(
                first["weight_code_transform"],
                "identity_tile_major_no_requantization",
            )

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
