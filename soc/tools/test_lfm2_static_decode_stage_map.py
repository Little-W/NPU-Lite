#!/usr/bin/env python3
"""Unit tests for the LFM2 static-decode stage-map exporter."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "lfm2_static_decode_stage_map", TOOLS / "lfm2_static_decode_stage_map.py"
)
assert SPEC is not None and SPEC.loader is not None
STAGE_MAP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = STAGE_MAP
SPEC.loader.exec_module(STAGE_MAP)


def _manifest(command_count: int = 12) -> dict[str, object]:
    return {
        "format": "lfm2_static_decode_dispatch_v1",
        "metadata": {"command_count": command_count},
        "stages": [
            {"stage": "embedding", "kind": "embedding", "command_count": 3},
            {"stage": "layer_0", "kind": "shortconv", "command_count": 9},
        ],
    }


class LFM2StaticDecodeStageMapTests(unittest.TestCase):
    def test_writes_cumulative_ordered_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "decode.manifest.json"
            output = root / "decode.stage_map.tsv"
            manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
            stage_map = STAGE_MAP.build_stage_map(manifest)
            self.assertEqual(stage_map.token_command_count, 12)
            self.assertEqual(
                [item.cumulative_completed for item in stage_map.stages], [3, 12]
            )
            STAGE_MAP.write_stage_map(stage_map, output)
            self.assertEqual(
                output.read_text(encoding="utf-8"),
                "format\tlfm2_soc_stage_map_v1\n"
                "token_command_count\t12\n"
                "stage\tembedding\tembedding\t3\n"
                "stage\tlayer_0\tshortconv\t12\n",
            )

    def test_rejects_mismatched_total_and_tsv_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "bad.manifest.json"
            document = _manifest(13)
            document["stages"][0]["stage"] = "bad\tstage"  # type: ignore[index]
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(STAGE_MAP.LFM2StageMapError, "TSV"):
                STAGE_MAP.build_stage_map(manifest)

            document = _manifest(13)
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(STAGE_MAP.LFM2StageMapError, "total"):
                STAGE_MAP.build_stage_map(manifest)


if __name__ == "__main__":
    unittest.main()
