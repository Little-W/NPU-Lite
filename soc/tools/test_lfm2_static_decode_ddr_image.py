#!/usr/bin/env python3
"""Tests for the single-file LFM2 static-decode DDR packer."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "lfm2_static_decode_ddr_image", TOOLS / "lfm2_static_decode_ddr_image.py"
)
assert SPEC is not None and SPEC.loader is not None
IMAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = IMAGE
SPEC.loader.exec_module(IMAGE)


AREF = 1 << 24


def _write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


def _layout(base: int) -> dict[str, object]:
    return {
        "format": "lfm2_soc_ddr_layout_v1",
        "m_axi": {"base": base, "limit": base + 0x05001000},
        "command": {"address": base, "bytes": 32, "file": "commands.bin"},
        "l1_state_init_program": {
            "address": base + 0x1000,
            "bytes": 32,
            "command_count": 2,
            "file": "state-init.bin",
        },
        "regions": {
            "input": {
                "address": base + 1 * AREF,
                "bytes": 63,
                "file": "embedding.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "weight": {
                "address": base + 2 * AREF,
                "bytes": 101,
                "file": "weights.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "work": {
                "address": base + 3 * AREF,
                "bytes": 96,
                "file": None,
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "output": {
                "address": base + 4 * AREF,
                "bytes": 128,
                "file": None,
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "kv": {
                "address": base + 5 * AREF,
                "bytes": 45,
                "file": "kv.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
        },
        "tokenizer": {
            "address": base + 0x3000,
            "bytes": 57,
            "file": "tokenizer.bin",
        },
    }


class LFM2StaticDecodeDdrImageTests(unittest.TestCase):
    def _write_fixture(self, directory: Path) -> tuple[Path, dict[str, bytes]]:
        base = 0x1000000000
        payloads = {
            "commands.bin": b"C" * 32,
            "state-init.bin": b"S" * 32,
            "embedding.bin": b"E" * 63,
            "weights.bin": b"W" * 101,
            "kv.bin": b"K" * 45,
            "tokenizer.bin": b"T" * 57,
        }
        for name, payload in payloads.items():
            _write(directory / name, payload)
        layout_path = directory / "layout.json"
        layout_path.write_text(json.dumps(_layout(base)), encoding="utf-8")
        return layout_path, payloads

    def test_pack_preserves_physical_offsets_and_zero_holes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            layout_path, payloads = self._write_fixture(root)
            image_path = root / "lfm2.ddr.bin"
            manifest_path = root / "lfm2.ddr.json"
            document = IMAGE.pack_ddr_image(layout_path, image_path, manifest_path)

            self.assertEqual(document["format"], IMAGE.IMAGE_FORMAT)
            self.assertEqual(document["image"]["physical_base"], 0x1000000000)
            self.assertEqual(len(document["segments"]), 6)
            self.assertEqual(len(document["zero_regions"]), 2)
            self.assertEqual(image_path.stat().st_size, document["image"]["logical_bytes"])
            self.assertLessEqual(
                document["image"]["allocated_bytes"], document["image"]["logical_bytes"]
            )

            expected_by_name = {
                "command": payloads["commands.bin"],
                "l1_state_init_program": payloads["state-init.bin"],
                "regions.input": payloads["embedding.bin"],
                "regions.weight": payloads["weights.bin"],
                "regions.kv": payloads["kv.bin"],
                "tokenizer": payloads["tokenizer.bin"],
            }
            with image_path.open("rb") as packed:
                for record in document["segments"]:
                    packed.seek(record["image_offset"])
                    self.assertEqual(
                        packed.read(record["bytes"]), expected_by_name[record["name"]]
                    )
                for record in document["zero_regions"]:
                    packed.seek(record["image_offset"])
                    self.assertEqual(packed.read(record["bytes"]), b"\0" * record["bytes"])
                # This is an alignment hole rather than an explicitly named
                # work/output region, so it checks the sparse-file contract.
                packed.seek(0x8000)
                self.assertEqual(packed.read(64), b"\0" * 64)

            result = IMAGE.verify_ddr_image(manifest_path)
            self.assertEqual(result["segment_count"], 6)
            self.assertEqual(result["checked_segment_bytes"], sum(map(len, payloads.values())))
            self.assertEqual(result["logical_bytes"], image_path.stat().st_size)

            # Segment SHA validation catches a wrong byte without needing to
            # load the full sparse image into memory.
            with image_path.open("r+b") as packed:
                packed.seek(0)
                packed.write(b"X")
            with self.assertRaisesRegex(IMAGE.LFM2DdrImageError, "SHA-256"):
                IMAGE.verify_ddr_image(manifest_path)

    def test_rejects_non_aref_aligned_or_overlapping_regions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            layout_path, _ = self._write_fixture(root)
            document = json.loads(layout_path.read_text(encoding="utf-8"))
            document["regions"]["input"]["address"] += 8
            layout_path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(IMAGE.LFM2DdrImageError, "AREF aligned"):
                IMAGE.load_ddr_layout(layout_path)

            document = _layout(0x1000000000)
            document["regions"]["weight"]["address"] = document["regions"]["input"]["address"]
            layout_path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(IMAGE.LFM2DdrImageError, "overlaps"):
                IMAGE.load_ddr_layout(layout_path)


if __name__ == "__main__":
    unittest.main()
