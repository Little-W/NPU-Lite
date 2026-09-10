from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend.qwen25_awq_compositor import FORMAT as COMPOSITION_FORMAT
from compiler.tvm_backend.qwen25_weight_window_repacker import (
    ADDRESS_OFFSET_MAX,
    Qwen25WeightWindowRepackError,
    plan_repack,
    repack,
    verify_repack,
)

REPOSITORY = Path(__file__).resolve().parents[2]
REAL_V7 = REPOSITORY / ".work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v7"


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _composition_sha(document: dict) -> str:
    return _sha256(
        json.dumps(
            document,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def _fixture(root: Path) -> Path:
    composition = root / "composition"
    composition.mkdir()
    weights = bytes(range(256)) + bytes(range(128))
    parameters = b"p" * 64 + b"q" * 64 + b"r" * 128
    (composition / "weights.w4.bin").write_bytes(weights)
    (composition / "parameters.mqr1_bias_i32.bin").write_bytes(parameters)
    weight_ranges = ((0, 128), (128, 128), (256, 128))
    parameter_ranges = ((0, 64), (64, 64), (128, 128))
    segments = []
    for index, (
        (weight_offset, weight_size),
        (parameter_offset, parameter_size),
    ) in enumerate(zip(weight_ranges, parameter_ranges, strict=True)):
        segments.append(
            {
                "name": f"segment_{index}",
                "linear_index": index,
                "weight_image": {
                    "offset": weight_offset,
                    "size_bytes": weight_size,
                },
                "parameter_image": {
                    "offset": parameter_offset,
                    "size_bytes": parameter_size,
                },
                "base_bindings": {
                    "input": {"kind": "runtime_activation", "byte_offset": 0},
                    "weight": {
                        "file": "weights.w4.bin",
                        "byte_offset": weight_offset,
                    },
                    "work": {
                        "file": "parameters.mqr1_bias_i32.bin",
                        "byte_offset": parameter_offset,
                    },
                },
            }
        )
    document = {
        "format": COMPOSITION_FORMAT,
        "linears": [{"name": f"linear_{index}"} for index in range(3)],
        "segments": segments,
        "artifacts": {
            "weights": {
                "file": "weights.w4.bin",
                "size_bytes": len(weights),
                "sha256": _sha256(weights),
            },
            "parameters": {
                "file": "parameters.mqr1_bias_i32.bin",
                "size_bytes": len(parameters),
                "sha256": _sha256(parameters),
            },
        },
    }
    document["composition_sha256"] = _composition_sha(document)
    (composition / "composition.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return composition


class Qwen25WeightWindowRepackerTest(unittest.TestCase):
    def test_repack_maps_segment_pairs_and_restores_dynamic_window(self) -> None:
        roots = (
            {
                "name": "dynamic_weight",
                "base_select": "weight",
                "base_select_id": 2,
                "logical_window_first": 0,
                "logical_window_count": 2,
                "dynamic_weight_window": True,
            },
            {
                "name": "static_work_overflow",
                "base_select": "work",
                "base_select_id": 3,
                "logical_window_first": 2,
                "logical_window_count": 1,
                "dynamic_weight_window": False,
            },
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            composition = _fixture(root)
            output = root / "repacked"
            result = repack(
                composition,
                output,
                address_window_bytes=256,
                roots=roots,
                expected_linear_count=3,
                expected_segment_count=3,
            )
            self.assertEqual(result["shared_image"]["window_count"], 3)
            self.assertEqual(result["coverage"]["activation_bytes_copied"], 0)
            self.assertEqual(
                [item["weight"]["logical_window"] for item in result["segments"]],
                [0, 1, 2],
            )
            self.assertEqual(result["segments"][2]["weight"]["base_select"], "work")
            self.assertIsNone(result["segments"][2]["weight"]["weight_window"])
            self.assertEqual(
                result["addressing"]["window_switches"],
                [
                    {
                        "before_segment_index": 1,
                        "opcode": "SET_WEIGHT_WINDOW",
                        "weight_window": 1,
                    },
                    {
                        "after_segment_index": 2,
                        "opcode": "SET_WEIGHT_WINDOW",
                        "weight_window": 0,
                        "restore": True,
                    },
                ],
            )
            self.assertEqual(verify_repack(composition, output), result)

    def test_verify_rejects_changed_packed_byte(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            composition = _fixture(root)
            output = root / "repacked"
            repack(
                composition,
                output,
                expected_linear_count=3,
                expected_segment_count=3,
            )
            image = output / "shared_weight_constants.bin"
            with image.open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
            with self.assertRaisesRegex(
                Qwen25WeightWindowRepackError, "shared image bytes or SHA-256"
            ):
                verify_repack(composition, output)

    @unittest.skipUnless(
        (REAL_V7 / "composition.json").is_file(), "real v7 composition unavailable"
    )
    def test_real_v7_fits_seventeen_roots_and_is_reversible(self) -> None:
        plan, _weight, _parameter = plan_repack(REAL_V7)
        self.assertEqual(plan["coverage"]["linear_count"], 169)
        composition = json.loads(
            (REAL_V7 / "composition.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            plan["coverage"]["segment_count"], len(composition["segments"])
        )
        self.assertEqual(plan["shared_image"]["window_count"], 17)
        self.assertEqual(len(plan["addressing"]["roots"]), 2)
        self.assertTrue(
            all(
                root["gaddr_region_bytes"] <= 1 << 24
                for root in plan["addressing"]["roots"]
            )
        )
        self.assertEqual(plan["coverage"]["activation_bytes_copied"], 0)
        self.assertTrue(
            all(
                item["weight"]["logical_window"] == item["parameter"]["logical_window"]
                for item in plan["segments"]
            )
        )
        self.assertTrue(
            all(
                item[label]["byte_offset"] <= ADDRESS_OFFSET_MAX
                and item[label]["byte_offset"] + item[label]["size_bytes"] <= 1 << 24
                for item in plan["segments"]
                for label in ("weight", "parameter")
            )
        )


if __name__ == "__main__":
    unittest.main()
