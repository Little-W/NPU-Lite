#!/usr/bin/env python3
"""Unit tests for the sparse LFM2 static-decode DDR map writer."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "lfm2_static_decode_ddr_map", TOOLS / "lfm2_static_decode_ddr_map.py"
)
assert SPEC is not None and SPEC.loader is not None
MAP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MAP
SPEC.loader.exec_module(MAP)


def _write(path: Path, size: int, fill: bytes = b"\0") -> None:
    path.write_bytes(fill * size)


def _state_fill_image(command_count: int) -> bytes:
    # The opcode selector is command[127:122], or bits [63:58] of its
    # little-endian high uint64 word.  DMA FILL uses selector 7.
    high = 7 << 58
    return b"".join((0).to_bytes(8, "little") + high.to_bytes(8, "little")
                     for _ in range(command_count))


def _layout(base: int) -> dict[str, object]:
    return {
        "format": "lfm2_soc_ddr_layout_v1",
        "fixed_position": True,
        "maximum_new_tokens": 1,
        "m_axi": {"base": base, "limit": base + 0x1000000},
        "command": {"address": base, "bytes": 32, "file": "commands.bin"},
        "l1_state_init_program": {
            "address": base + 0x100,
            "bytes": 32,
            "command_count": 2,
            "file": "state.bin",
        },
        "regions": {
            "input": {"address": base + 0x1000, "bytes": 64, "file": "input.bin"},
            "weight": {"address": base + 0x2000, "bytes": 64, "file": "weight.bin"},
            "work": {"address": base + 0x3000, "bytes": 128, "file": None},
            "output": {"address": base + 0x4000, "bytes": 128, "file": None},
            "kv": {"address": base + 0x5000, "bytes": 64, "file": "kv.bin"},
        },
        "tokenizer": {"address": base + 0x6000, "bytes": 64, "file": "tokenizer.bin"},
    }


class LFM2StaticDecodeDdrMapTests(unittest.TestCase):
    def _write_fixture(self, directory: Path) -> Path:
        base = 0x1000000000
        layout = _layout(base)
        _write(directory / "commands.bin", 32, b"C")
        (directory / "state.bin").write_bytes(_state_fill_image(2))
        for name in ("input.bin", "weight.bin", "kv.bin", "tokenizer.bin"):
            _write(directory / name, 64, b"I")
        path = directory / "layout.json"
        path.write_text(json.dumps(layout), encoding="utf-8")
        return path

    @staticmethod
    def _write_image_manifest(
        directory: Path, ddr_map: object, image: Path
    ) -> Path:
        required_bytes = MAP._required_mapped_bytes(ddr_map)
        document = {
            "format": "lfm2_static_decode_ddr_image_v1",
            "image": {
                "file": image.name,
                "physical_base": ddr_map.base,
                "physical_limit": ddr_map.limit,
                "logical_bytes": required_bytes,
            },
            "segments": [
                {
                    "name": segment.name,
                    "physical_address": segment.address,
                    "bytes": segment.bytes,
                    "image_offset": segment.address - ddr_map.base,
                }
                for segment in ddr_map.segments
            ],
        }
        manifest = directory / "deployment.ddr.manifest.json"
        manifest.write_text(json.dumps(document), encoding="utf-8")
        return manifest

    def test_writes_independent_immutable_segments_and_sparse_regions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "map.tsv"
            ddr_map = MAP.build_ddr_map(self._write_fixture(root))
            MAP.write_ddr_map(ddr_map, output)
            text = output.read_text(encoding="utf-8")
            self.assertIn("format\tlfm2_soc_ddr_map_v1\n", text)
            self.assertIn("state_init_command_count\t2\n", text)
            self.assertIn("state_init_dma_fill_commands\t2\n", text)
            self.assertIn("segment\tcommand\t", text)
            self.assertIn("segment\tl1_state_init_program\t", text)
            self.assertIn("zero\twork\t", text)
            self.assertIn("zero\toutput\t", text)
            self.assertEqual(len(ddr_map.segments), 6)
            self.assertEqual(len(ddr_map.zero_regions), 2)

    def test_rejects_non_fill_state_command_and_overlapping_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            layout_path = self._write_fixture(root)
            (root / "state.bin").write_bytes(b"\0" * 32)
            with self.assertRaisesRegex(MAP.LFM2DdrMapError, "not DMA FILL"):
                MAP.build_ddr_map(layout_path)

            (root / "state.bin").write_bytes(_state_fill_image(2))
            document = json.loads(layout_path.read_text(encoding="utf-8"))
            document["regions"]["weight"]["address"] = document["regions"]["input"]["address"]
            layout_path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(MAP.LFM2DdrMapError, "overlaps"):
                MAP.build_ddr_map(layout_path)

    def test_contiguous_package_map_uses_layout_span_without_copying(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ddr_map = MAP.build_ddr_map(self._write_fixture(root))
            package = root / "deployment.ddr"
            required_bytes = MAP._required_mapped_bytes(ddr_map)
            # A sparse file models a deployed image with optional trailing
            # transport padding without allocating the whole logical span.
            with package.open("wb") as stream:
                stream.truncate(required_bytes + 4096)
            output = root / "package-map.tsv"
            MAP.write_ddr_map(ddr_map, output, package_path=package)
            text = output.read_text(encoding="utf-8")
            self.assertIn(
                f"segment\tpackage\t0x{ddr_map.base:x}\t{required_bytes}\t",
                text,
            )
            self.assertNotIn("zero\twork\t", text)
            self.assertNotIn("zero\toutput\t", text)

            too_small = root / "too-small.ddr"
            with too_small.open("wb") as stream:
                stream.truncate(required_bytes - 1)
            with self.assertRaisesRegex(MAP.LFM2DdrMapError, "do not cover"):
                MAP.write_ddr_map(ddr_map, root / "bad-map.tsv", package_path=too_small)

    def test_image_manifest_derives_and_checks_contiguous_aperture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ddr_map = MAP.build_ddr_map(self._write_fixture(root))
            package = root / "deployment.ddr"
            with package.open("wb") as stream:
                stream.truncate(MAP._required_mapped_bytes(ddr_map))
            manifest = self._write_image_manifest(root, ddr_map, package)
            output = root / "manifest-map.tsv"
            MAP.write_ddr_map(ddr_map, output, image_manifest_path=manifest)
            text = output.read_text(encoding="utf-8")
            self.assertIn(
                f"segment\tpackage\t0x{ddr_map.base:x}\t"
                f"{MAP._required_mapped_bytes(ddr_map)}\t",
                text,
            )

            document = json.loads(manifest.read_text(encoding="utf-8"))
            document["image"]["physical_base"] += 8
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(MAP.LFM2DdrMapError, "physical aperture"):
                MAP.write_ddr_map(ddr_map, root / "bad-manifest-map.tsv",
                                  image_manifest_path=manifest)


if __name__ == "__main__":
    unittest.main()
