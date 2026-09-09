from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:  # pragma: no cover - depends on the local test environment.
    np = None
    save_file = None

from compiler.tvm_backend.awq_safetensors_manifest import (
    MANIFEST_FORMAT,
    AwqSafetensorsManifestError,
    render_awq_safetensors_manifest,
    scan_awq_safetensors_checkpoint,
    write_awq_safetensors_manifest,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_config(directory: Path, group_size: int = 8) -> None:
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


def _fixture_tensors(*, scales_columns: int = 24, include_qzeros: bool = True) -> dict:
    assert np is not None
    prefix = "model.layers.0.mlp.gate_proj"
    tensors = {
        f"{prefix}.qweight": np.arange(16 * 3, dtype=np.int32).reshape(16, 3),
        f"{prefix}.scales": np.ones((2, scales_columns), dtype=np.float16),
        f"{prefix}.g_idx": np.arange(16, dtype=np.int32) // 8,
        f"{prefix}.bias": np.zeros((24,), dtype=np.float16),
        "model.embed_tokens.weight": np.zeros((32, 16), dtype=np.float16),
        "lm_head.weight": np.ones((32, 16), dtype=np.float16),
        "model.layers.0.input_layernorm.weight": np.ones((16,), dtype=np.float16),
        "model.norm.weight": np.ones((16,), dtype=np.float16),
    }
    if include_qzeros:
        tensors[f"{prefix}.qzeros"] = np.full((2, 3), 7, dtype=np.int32)
    return tensors


def _primary_repository_root() -> Path | None:
    """Find the shared root when this test runs from an auxiliary worktree."""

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


def _local_qwen25_awq_checkpoint() -> Path | None:
    candidates: list[Path] = []
    configured = os.environ.get("NPU_QWEN25_AWQ_CHECKPOINT")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(ROOT / ".work/models/qwen25_awq")
    primary = _primary_repository_root()
    if primary is not None:
        candidates.append(primary / ".work/models/qwen25_awq")
    for candidate in candidates:
        if (candidate / "model.safetensors").is_file():
            return candidate
    return None


@unittest.skipUnless(
    np is not None and save_file is not None,
    "numpy and safetensors.numpy are required for AWQ safetensors fixtures",
)
class AwqSafetensorsManifestTests(unittest.TestCase):
    def _write_single_fixture(
        self,
        directory: Path,
        *,
        scales_columns: int = 24,
        include_qzeros: bool = True,
    ) -> Path:
        assert save_file is not None
        _write_config(directory)
        checkpoint = directory / "model.safetensors"
        save_file(_fixture_tensors(
            scales_columns=scales_columns, include_qzeros=include_qzeros
        ), str(checkpoint), metadata={"format": "pt"})
        return checkpoint

    def test_single_file_manifest_is_complete_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            checkpoint = self._write_single_fixture(directory)
            manifest = scan_awq_safetensors_checkpoint(checkpoint)
            output = directory / "awq.manifest.json"
            written = write_awq_safetensors_manifest(checkpoint, output)

            self.assertEqual(manifest, written)
            self.assertEqual(manifest["format"], MANIFEST_FORMAT)
            self.assertEqual(manifest["source"]["checkpoint_kind"], "single_file")
            self.assertTrue(manifest["source"]["metadata_only"])
            self.assertEqual(len(manifest["quantized_linears"]), 1)
            linear = manifest["quantized_linears"][0]
            self.assertEqual(linear["name"], "model.layers.0.mlp.gate_proj")
            self.assertEqual(linear["logical_shape"], {"k": 16, "n": 24})
            self.assertEqual(
                linear["group_shape"],
                {"count": 2, "last_group_k": 8, "size": 8,
                 "size_source": "config.quantization_config.group_size"},
            )
            self.assertTrue(linear["has_g_idx"])
            self.assertTrue(linear["has_bias"])
            self.assertEqual(
                linear["component_bytes"],
                {"bias": 48, "g_idx": 64, "qweight": 192,
                 "qzeros": 24, "scales": 96},
            )
            self.assertEqual(linear["parameter_bytes"], 424)

            retained = {item["name"]: item for item in manifest["retained_tensors"]}
            self.assertEqual(retained["model.embed_tokens.weight"]["role"], "embedding")
            self.assertEqual(retained["lm_head.weight"]["role"], "lm_head")
            self.assertEqual(retained["model.norm.weight"]["role"], "norm")
            coverage = manifest["coverage"]
            self.assertEqual(coverage["quantized_linear_count"], 1)
            self.assertEqual(coverage["quantized_linear_parameter_bytes"], 424)
            self.assertEqual(coverage["retained_tensor_count"], 4)
            self.assertEqual(coverage["retained_tensor_bytes"], 2112)
            self.assertEqual(coverage["total_tensor_count"], 9)
            self.assertEqual(coverage["total_tensor_bytes"], 2536)
            self.assertEqual(coverage["accounted_tensor_bytes"], 2536)
            self.assertEqual(coverage["accounted_tensor_count"], 9)
            self.assertEqual(output.read_text(encoding="utf-8"), render_awq_safetensors_manifest(manifest))
            self.assertEqual(
                render_awq_safetensors_manifest(manifest),
                render_awq_safetensors_manifest(scan_awq_safetensors_checkpoint(directory)),
            )

    def test_indexed_shards_can_split_a_linear_group(self) -> None:
        assert save_file is not None
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            _write_config(directory)
            tensors = _fixture_tensors()
            first_names = {
                "model.layers.0.mlp.gate_proj.qweight",
                "model.layers.0.mlp.gate_proj.scales",
                "model.embed_tokens.weight",
                "lm_head.weight",
            }
            first = {name: tensor for name, tensor in tensors.items() if name in first_names}
            second = {name: tensor for name, tensor in tensors.items() if name not in first_names}
            first_file = "model-00001-of-00002.safetensors"
            second_file = "model-00002-of-00002.safetensors"
            save_file(first, str(directory / first_file), metadata={"format": "pt"})
            save_file(second, str(directory / second_file), metadata={"format": "pt"})
            weight_map = {
                name: first_file if name in first else second_file
                for name in sorted(tensors)
            }
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
                encoding="utf-8",
            )

            manifest = scan_awq_safetensors_checkpoint(directory)
            self.assertEqual(manifest["source"]["checkpoint_kind"], "indexed_shards")
            self.assertEqual(manifest["source"]["index_file"], "model.safetensors.index.json")
            self.assertEqual(
                [item["file"] for item in manifest["source"]["files"]],
                [first_file, second_file],
            )
            linear = manifest["quantized_linears"][0]
            self.assertEqual(linear["tensors"]["qweight"]["file"], first_file)
            self.assertEqual(linear["tensors"]["qzeros"]["file"], second_file)
            self.assertEqual(linear["logical_shape"], {"k": 16, "n": 24})

    def test_incomplete_awq_group_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            checkpoint = self._write_single_fixture(
                Path(raw_directory), include_qzeros=False
            )
            with self.assertRaisesRegex(AwqSafetensorsManifestError, "incomplete"):
                scan_awq_safetensors_checkpoint(checkpoint)

    def test_bad_group_scale_shape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            checkpoint = self._write_single_fixture(
                Path(raw_directory), scales_columns=23
            )
            with self.assertRaisesRegex(AwqSafetensorsManifestError, "scales shape"):
                scan_awq_safetensors_checkpoint(checkpoint)

    def test_local_qwen25_awq_checkpoint_structure_gate(self) -> None:
        checkpoint = _local_qwen25_awq_checkpoint()
        if checkpoint is None:
            self.skipTest("local .work/models/qwen25_awq checkpoint is unavailable")
        manifest = scan_awq_safetensors_checkpoint(checkpoint)
        coverage = manifest["coverage"]
        self.assertEqual(coverage["quantized_linear_count"], 168)
        self.assertEqual(coverage["quantized_linear_with_g_idx_count"], 0)
        self.assertEqual(coverage["quantized_linear_with_bias_count"], 72)
        self.assertEqual(coverage["quantized_linear_tensor_count"], 576)
        self.assertEqual(coverage["quantized_linear_parameter_bytes"], 185957376)
        self.assertEqual(coverage["retained_tensor_count"], 51)
        self.assertEqual(coverage["retained_tensor_bytes"], 544626432)
        self.assertEqual(coverage["total_tensor_count"], 627)
        self.assertEqual(coverage["total_tensor_bytes"], 730583808)
        self.assertEqual(coverage["accounted_tensor_bytes"], 730583808)
        self.assertEqual(coverage["accounted_tensor_count"], 627)
        self.assertEqual(
            coverage["quantized_bytes_by_component"],
            {
                "bias": 55296,
                "g_idx": 0,
                "qweight": 178913280,
                "qzeros": 1397760,
                "scales": 5591040,
            },
        )
        self.assertEqual(
            coverage["retained_tensors_by_role"],
            {"embedding": 1, "lm_head": 1, "norm": 49},
        )
        self.assertTrue(all(
            linear["group_shape"]["size"] == 128
            and linear["group_shape"]["size_source"] == "config.quantization_config.group_size"
            for linear in manifest["quantized_linears"]
        ))


if __name__ == "__main__":
    unittest.main()
