from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from safetensors.numpy import save_file
except ImportError:  # pragma: no cover - local environment dependency.
    save_file = None

from compiler.tvm_backend.awq_safetensors_manifest import (
    scan_awq_safetensors_checkpoint,
)
from compiler.tvm_backend.awq_w4a8_lowering import AWQ_REVERSE_ORDER
from compiler.tvm_backend.qwen25_awq_compositor import (
    CompositionArtifactReader,
    LM_HEAD_SCALE_CORRECTION_FORMAT,
    ModelCompositionPlan,
    Qwen25AwqCompositionError,
    _CheckpointReader,
    _lm_head_plan,
    _load_lm_head_scale_correction,
    WEIGHT_L1_BASE,
    compose_model,
    plan_model_composition,
    quantize_dense_symmetric_w4,
    verify_composition_hash,
)
from compiler.tvm_backend.qwen25_w4a8_calibration import (
    FORMAT as CALIBRATION_FORMAT,
    attach_calibration_hash,
)


ROOT = Path(__file__).resolve().parents[2]


def _pack_autoawq_words(logical: np.ndarray) -> np.ndarray:
    values = np.asarray(logical, dtype=np.uint8)
    raw = np.empty_like(values)
    for block_start in range(0, values.shape[1], 8):
        for result_lane, raw_lane in enumerate(AWQ_REVERSE_ORDER):
            raw[:, block_start + raw_lane] = values[
                :, block_start + result_lane
            ]
    words = np.zeros((values.shape[0], values.shape[1] // 8), dtype=np.uint32)
    for lane in range(8):
        words |= raw[:, lane::8].astype(np.uint32) << np.uint32(4 * lane)
    return words.view(np.int32)


def _write_fixture(
    directory: Path, *, k: int = 256, n: int = 24, group_size: int = 128
) -> tuple[dict, dict]:
    name = "model.layers.0.mlp.gate_proj"
    group_count = k // group_size
    codes = np.fromfunction(
        lambda row, column: (row * 3 + column * 5 + 1) % 16,
        (k, n),
        dtype=int,
    ).astype(np.uint8)
    zero_points = np.fromfunction(
        lambda group, column: (group * 7 + column * 3 + 2) % 16,
        (group_count, n),
        dtype=int,
    ).astype(np.uint8)
    tensors = {
        f"{name}.qweight": _pack_autoawq_words(codes),
        f"{name}.qzeros": _pack_autoawq_words(zero_points),
        f"{name}.scales": np.full((group_count, n), 0.125, dtype=np.float16),
        f"{name}.bias": np.linspace(-0.2, 0.2, n, dtype=np.float16),
        "model.embed_tokens.weight": np.zeros((32, 16), dtype=np.float16),
        "lm_head.weight": np.ones((32, 16), dtype=np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((16,), dtype=np.float16),
        "model.norm.weight": np.ones((16,), dtype=np.float16),
    }
    save_file(tensors, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "bits": 4,
                    "group_size": group_size,
                    "quant_method": "awq",
                    "version": "gemm",
                    "zero_point": True,
                }
            }
        ),
        encoding="utf-8",
    )
    manifest = scan_awq_safetensors_checkpoint(directory)
    calibration = attach_calibration_hash(
        {
            "format": CALIBRATION_FORMAT,
            "coverage": {"quantized_linear_names": [name]},
            "tensors": [
                {
                    "name": f"{name}.input",
                    "quantization": {
                        "dtype": "int8",
                        "scale": 0.25,
                        "zero_point": 0,
                    },
                },
                {
                    "name": f"{name}.output",
                    "quantization": {
                        "dtype": "int8",
                        "scale": 0.125,
                        "zero_point": 0,
                    },
                },
            ],
        }
    )
    return manifest, calibration


def _primary_repository_root() -> Path | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    common = Path(completed.stdout.strip())
    if not common.is_absolute():
        common = ROOT / common
    return common.resolve().parent


def _real_sources() -> tuple[Path, Path] | None:
    candidates: list[Path] = []
    configured = os.environ.get("NPU_QWEN25_AWQ_CHECKPOINT")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(ROOT / ".work/models/qwen25_awq")
    primary = _primary_repository_root()
    if primary is not None:
        candidates.append(primary / ".work/models/qwen25_awq")
    for checkpoint in candidates:
        calibration = checkpoint.parents[1] / "qwen2_5_0_5b_int4/qwen25_w4a8_calibration.json"
        if (checkpoint / "model.safetensors").is_file() and calibration.is_file():
            return checkpoint, calibration
    return None


def _real_composition() -> Path | None:
    roots = [ROOT]
    primary = _primary_repository_root()
    if primary is not None:
        roots.append(primary)
    for root in roots:
        for version in ("v7", "v1"):
            candidate = (
                root
                / f".work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_{version}"
            )
            if (candidate / "composition.json").is_file():
                return candidate
    return None


@unittest.skipUnless(save_file is not None, "safetensors is required")
class Qwen25AwqCompositorTests(unittest.TestCase):
    def test_dense_lm_head_is_offline_quantized_per_group(self) -> None:
        dense = np.zeros((3, 128), dtype=np.float16)
        dense[0] = np.linspace(-1.0, 1.0, 128, dtype=np.float16)
        dense[1] = 0.5
        weights = quantize_dense_symmetric_w4(dense, group_size=64)
        self.assertEqual(weights.codes.shape, (128, 3))
        self.assertEqual(weights.zero_points.shape, (2, 3))
        self.assertTrue(np.all(weights.zero_points == 8))
        restored = (
            weights.codes.astype(np.float32) - weights.zero_points.repeat(64, axis=0)
        ) * weights.scales.repeat(64, axis=0)
        self.assertLess(float(np.max(np.abs(restored.T - dense))), 0.08)

    def test_dense_lm_head_can_share_scale_across_output_columns(self) -> None:
        dense = np.zeros((4, 64), dtype=np.float16)
        dense[0] = 0.25
        dense[1] = 1.0
        dense[2] = 0.5
        dense[3] = 2.0
        weights = quantize_dense_symmetric_w4(
            dense, group_size=64, shared_output_columns=2
        )
        self.assertEqual(weights.scales[0, 0], weights.scales[0, 1])
        self.assertEqual(weights.scales[0, 2], weights.scales[0, 3])
        self.assertNotEqual(weights.scales[0, 0], weights.scales[0, 2])

    def test_lm_head_scale_correction_preserves_codes_and_changes_only_scales(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dense_lm_head = np.linspace(-1.0, 1.0, 32 * 128, dtype=np.float32).reshape(
                32, 128
            )
            class Reader:
                def read(self, name: str) -> np.ndarray:
                    self_name = name
                    if self_name == "lm_head.weight":
                        return dense_lm_head
                    raise AssertionError(self_name)

            plan = ModelCompositionPlan(
                manifest={"quantization": {"declared_group_size": 128}},
                calibration={
                    "tensors": [
                        {
                            "name": "model.norm.output",
                            "quantization": {"scale": 1.0, "zero_point": 0},
                        },
                        {
                            "name": "lm_head.output",
                            "quantization": {"scale": 1.0, "zero_point": 0},
                        },
                    ]
                },
                linears=(),
            )
            correction_path = root / "correction.npz"
            multipliers = np.linspace(0.75, 1.25, 32, dtype=np.float32)
            np.savez(
                correction_path,
                metadata_json=np.asarray(
                    json.dumps(
                        {
                            "format": LM_HEAD_SCALE_CORRECTION_FORMAT,
                            "vocab_size": 32,
                        }
                    )
                ),
                multipliers=multipliers,
            )
            correction = _load_lm_head_scale_correction(
                correction_path, vocab_size=32
            )
            self.assertIsNotNone(correction)
            reader = Reader()
            baseline = _lm_head_plan(plan, reader)[1]
            baseline_plan = _lm_head_plan(plan, reader)[0]
            legacy_plan = _lm_head_plan(plan, reader, output_dtype="int8")[0]
            self.assertEqual(baseline_plan.output_dtype, "int16")
            self.assertEqual(legacy_plan.output_dtype, "int8")
            self.assertEqual(baseline_plan.output_scale, float(np.float32(127.0 / 32767.0)))
            self.assertEqual(legacy_plan.output_scale, 1.0)
            corrected = _lm_head_plan(plan, reader, scale_correction=correction)[1]
            np.testing.assert_array_equal(corrected.codes, baseline.codes)
            np.testing.assert_array_equal(
                corrected.zero_points, baseline.zero_points
            )
            np.testing.assert_allclose(
                corrected.scales, baseline.scales * multipliers[np.newaxis, :]
            )
            from compiler.tvm_backend.awq_w4a8_lowering import (
                lower_awq_w4a8_linear, MatrixRequantProfileWindow,
            )
            import struct
            lowering = lower_awq_w4a8_linear(
                "lm_head", corrected, activation_scale=1.0, activation_zero_point=0,
                output_scale=baseline_plan.output_scale, output_zero_point=0,
                output_dtype="int16", parameter_ddr_base=0,
                profile_window=MatrixRequantProfileWindow(0,65536),
                profile_slots=(256,), compact_requant_profile=True,
                ultra_compact_requant_profile=True,
            )
            words = struct.unpack("<32I", lowering.mqr1_ddr_image)
            self.assertEqual(len(set(words)), 32)
            for column, word in enumerate(words):
                self.assertEqual(word >> 30, 3)  # hardware INT16 code
                ratio = ((word & ((1 << 22)-1)) << 9) / 2.0**(((word >> 22) & 15)+23)
                self.assertAlmostEqual(
                    ratio / (corrected.scales[0,column] / baseline_plan.output_scale),
                    1.0, places=6,
                )

    def test_single_linear_artifacts_compile_and_use_only_npu_data_movement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            manifest, calibration = _write_fixture(checkpoint)
            output_dir = root / "composition"
            result = compose_model(
                checkpoint,
                manifest,
                calibration,
                output_dir,
                expected_linear_count=1,
                expected_layer_count=1,
            )

            self.assertEqual(result["coverage"]["linear_count"], 1)
            self.assertEqual(result["coverage"]["segment_count"], 1)
            self.assertEqual(result["coverage"]["matrix_command_count"], 2)
            self.assertEqual(result["coverage"]["linear_with_bias_count"], 1)
            self.assertEqual(result["linears"][0]["output_dtype"], "int16")
            self.assertAlmostEqual(
                result["linears"][0]["output_scale"],
                0.125 * 127.0 / 32767.0,
            )
            self.assertEqual(
                result["segments"][0]["runtime_io"]["output"]["dtype"],
                "int16",
            )
            self.assertTrue(verify_composition_hash(result))
            self.assertEqual(result["execution_contract"]["cpu_tensor_copy_operations"], 0)
            self.assertEqual(result["execution_contract"]["numeric_fallback_operations"], 0)
            document = json.loads(
                (output_dir / "segments.npuasm.jsonl").read_text(encoding="utf-8")
            )
            self.assertTrue(
                all(op["engine"] in ("dma", "matrix") for op in document["operations"])
            )
            matrix = [
                op for op in document["operations"] if op["opcode"] == "DIRECT_GEMM"
            ]
            self.assertEqual(len(matrix), 2)
            self.assertTrue(
                all(op["fields"]["matrix"]["accumulate_c"] for op in matrix)
            )
            self.assertTrue(
                all(
                    op["fields"]["matrix"]["awq_grouped_requant"]
                    and op["fields"]["matrix"]["k"] == 256
                    for op in matrix
                )
            )
            dma_names = [
                op["name"] for op in document["operations"] if op["engine"] == "dma"
            ]
            self.assertTrue(any(name.endswith("activation_dma") for name in dma_names))
            self.assertEqual(sum(name.endswith("bias_dma") for name in dma_names), 1)
            self.assertEqual(sum(name.endswith("weight_dma") for name in dma_names), 1)
            self.assertEqual(sum(name.endswith("mqr1_dma") for name in dma_names), 1)
            self.assertEqual(sum(name.endswith("output_dma") for name in dma_names), 0)
            operation_names = [op["name"] for op in document["operations"]]
            first_matrix_index = next(
                index
                for index, op in enumerate(document["operations"])
                if op["engine"] == "matrix"
            )
            weight_index = operation_names.index(
                next(name for name in dma_names if ".wb0.weight_dma" in name)
            )
            second_matrix_index = next(
                index
                for index, op in enumerate(document["operations"])
                if op["engine"] == "matrix" and index > first_matrix_index
            )
            self.assertLess(weight_index, first_matrix_index)
            self.assertLess(first_matrix_index, second_matrix_index)
            self.assertEqual(
                document["tensors"]["weight_l1_wb0"]["region_bytes"],
                (output_dir / "weights.w4.bin").stat().st_size,
            )
            self.assertEqual(
                (output_dir / "segments.cmd128.bin").stat().st_size,
                len(document["operations"]) * 16,
            )
            self.assertEqual(
                (output_dir / "weights.w4.bin").stat().st_size,
                2 * 2 * (128 * 16 // 2),
            )
            self.assertEqual(
                (output_dir / "parameters.mqr1_bias_i32.bin").stat().st_size,
                2 * (64 + 2 * 64),
            )
            self.assertEqual(
                result["segments"][0]["matrix_requant"]["record_format"],
                "MQR3",
            )
            reader = CompositionArtifactReader(output_dir)
            self.assertEqual(reader.assembler_document(0), document)
            self.assertEqual(
                len(reader.command_image(0)), len(document["operations"]) * 16
            )
            weight_path, weight_offset, weight_size = reader.static_base_binding(
                0, "weight"
            )
            self.assertEqual(weight_path, output_dir / "weights.w4.bin")
            self.assertEqual(weight_offset, 0)
            self.assertEqual(weight_size, 256 * 24 // 2 + 1024)

            second = root / "composition-second"
            repeated = compose_model(
                checkpoint,
                manifest,
                calibration,
                second,
                expected_linear_count=1,
                expected_layer_count=1,
            )
            self.assertEqual(
                repeated["composition_sha256"], result["composition_sha256"]
            )
            for artifact in result["artifacts"]:
                self.assertEqual(
                    repeated["artifacts"][artifact]["sha256"],
                    result["artifacts"][artifact]["sha256"],
                )
            (output_dir / "stale-marker").write_text("stale", encoding="utf-8")
            replaced = compose_model(
                checkpoint,
                manifest,
                calibration,
                output_dir,
                expected_linear_count=1,
                expected_layer_count=1,
                replace_existing=True,
            )
            self.assertEqual(
                replaced["composition_sha256"], result["composition_sha256"]
            )
            self.assertFalse((output_dir / "stale-marker").exists())

    def test_weight_blocks_use_ping_pong_l1_and_prefetch_next_block(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            manifest, calibration = _write_fixture(checkpoint, k=4096, n=128)
            output_dir = root / "composition"
            result = compose_model(
                checkpoint,
                manifest,
                calibration,
                output_dir,
                expected_linear_count=1,
                expected_layer_count=1,
            )

            self.assertEqual(result["segments"][0]["operation_counts"]["weight_dma"], 2)
            documents = [
                json.loads(line)
                for line in (output_dir / "segments.npuasm.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            first = documents[0]
            operation_names = [operation["name"] for operation in first["operations"]]
            first_matrix = next(
                index
                for index, operation in enumerate(first["operations"])
                if operation["engine"] == "matrix"
            )
            second_weight = operation_names.index(
                next(name for name in operation_names if ".wb1.weight_dma" in name)
            )
            second_matrix = next(
                index
                for index, operation in enumerate(first["operations"])
                if operation["engine"] == "matrix" and index > first_matrix
            )
            self.assertLess(first_matrix, second_weight)
            self.assertLess(second_weight, second_matrix)
            self.assertEqual(
                first["tensors"]["weight_l1_wb0"]["addr"], WEIGHT_L1_BASE
            )
            self.assertGreater(
                first["tensors"]["weight_l1_wb1"]["addr"], WEIGHT_L1_BASE
            )
    def test_model_plan_rejects_tampered_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            manifest, calibration = _write_fixture(checkpoint)
            calibration["tensors"][0]["quantization"]["scale"] = 99.0
            with self.assertRaisesRegex(Qwen25AwqCompositionError, "SHA-256"):
                plan_model_composition(
                    manifest,
                    calibration,
                    expected_linear_count=1,
                    expected_layer_count=1,
                )

    def test_model_plan_rejects_non_awq_runtime_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            manifest, calibration = _write_fixture(checkpoint)
            manifest["quantization"]["bits"] = 8
            with self.assertRaisesRegex(Qwen25AwqCompositionError, "4-bit AWQ"):
                plan_model_composition(
                    manifest,
                    calibration,
                    expected_linear_count=1,
                    expected_layer_count=1,
                )

    def test_l1_regions_are_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            manifest, calibration = _write_fixture(checkpoint)
            result = compose_model(
                checkpoint,
                manifest,
                calibration,
                root / "composition",
                expected_linear_count=1,
                expected_layer_count=1,
            )
            layout = result["l1_layout"]
            regions = [
                (layout["parameter_window"]["base"], layout["parameter_window"]["limit"]),
                (
                    layout["activation"]["base"],
                    layout["activation"]["base"] + layout["activation"]["max_bytes"],
                ),
                (
                    layout["weight"]["base"],
                    layout["weight"]["base"] + layout["weight"]["max_bytes"],
                ),
                (
                    layout["output_tile"]["base"],
                    layout["output_tile"]["base"] + layout["output_tile"]["bytes"],
                ),
            ]
            for index, (start, stop) in enumerate(regions):
                for other_start, other_stop in regions[:index]:
                    self.assertGreaterEqual(max(start, other_start), min(stop, other_stop))

    @unittest.skipUnless(_real_sources() is not None, "local Qwen2.5 artifacts unavailable")
    def test_real_checkpoint_and_calibration_cover_168_linears(self) -> None:
        sources = _real_sources()
        assert sources is not None
        checkpoint, calibration = sources
        manifest = scan_awq_safetensors_checkpoint(checkpoint)
        plan = plan_model_composition(manifest, calibration)
        self.assertEqual(len(plan.linears), 168)
        self.assertEqual({linear.layer for linear in plan.linears}, set(range(24)))
        self.assertEqual(sum(linear.has_bias for linear in plan.linears), 72)
        for layer in range(24):
            self.assertEqual(
                {linear.projection for linear in plan.linears if linear.layer == layer},
                {
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                },
            )

    @unittest.skipUnless(_real_composition() is not None, "real composition unavailable")
    def test_real_composition_has_disjoint_ranges_and_npu_only_dependencies(self) -> None:
        root = _real_composition()
        assert root is not None
        result = json.loads((root / "composition.json").read_text(encoding="utf-8"))
        self.assertTrue(verify_composition_hash(result))
        self.assertEqual(result["coverage"]["linear_count"], 169)
        self.assertEqual(result["coverage"]["lm_head_linear_count"], 1)
        self.assertEqual(result["linears"][-1]["name"], "lm_head")
        self.assertTrue(
            all(linear["output_dtype"] == "int16" for linear in result["linears"][:-1])
        )
        self.assertIn(result["linears"][-1]["output_dtype"], ("int8", "int16"))
        self.assertEqual(result["coverage"]["linear_with_bias_count"], 72)
        self.assertEqual(result["execution_contract"]["cpu_tensor_copy_operations"], 0)
        self.assertEqual(result["execution_contract"]["numeric_fallback_operations"], 0)
        self.assertEqual(result["execution_contract"]["runtime_model"], "awq_int4_w4a8")
        self.assertEqual(
            result["execution_contract"]["dense_fp32_usage"],
            "offline_calibration_only",
        )
        for image in ("weight_image", "parameter_image"):
            ranges = sorted(
                (
                    segment[image]["offset"],
                    segment[image]["offset"] + segment[image]["size_bytes"],
                )
                for segment in result["segments"]
            )
            self.assertTrue(
                all(ranges[index][0] >= ranges[index - 1][1] for index in range(1, len(ranges)))
            )
        document_count = 0
        with (root / "segments.npuasm.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                segment = result["segments"][document_count]
                has_bias = result["linears"][segment["linear_index"]]["has_bias"]
                document_count += 1
                document = json.loads(line)
                previous_names: set[str] = set()
                initialized_output_tiles: set[str] = set()
                for operation in document["operations"]:
                    self.assertIn(operation["engine"], ("dma", "matrix"))
                    self.assertTrue(
                        all(
                            dependency in previous_names
                            for dependency in operation.get("depends_on", [])
                        )
                    )
                    if operation["opcode"] == "DIRECT_GEMM":
                        tile_name = operation["name"].split(".")[-2].split("_g", 1)[0]
                        expected_accumulate = has_bias or tile_name in initialized_output_tiles
                        self.assertEqual(
                            operation["fields"]["matrix"]["accumulate_c"],
                            expected_accumulate,
                        )
                        initialized_output_tiles.add(tile_name)
                    previous_names.add(operation["name"])
        self.assertEqual(document_count, result["coverage"]["segment_count"])


if __name__ == "__main__":
    unittest.main()
