import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend.qwen25_promote_reusable_package import (
    PromotionError,
    promote,
)


class PromotionTest(unittest.TestCase):
    def _artifact(self, root: Path) -> tuple[Path, Path]:
        command = root / "commands.bin"
        package = root / "package.bin"
        command.write_bytes(b"command")
        package.write_bytes(b"package")
        manifest = {
            "reusable_context": True,
            "structural_compile_only": True,
            "context_export": {
                "mode": "reusable_ring",
                "kv_capacity_tokens": 32768,
                "position_independent": True,
            },
            "artifacts": {
                "commands": {
                    "file": command.name,
                    "bytes": command.stat().st_size,
                    "sha256": hashlib.sha256(command.read_bytes()).hexdigest(),
                },
                "reusable_package": {
                    "file": package.name,
                    "bytes": package.stat().st_size,
                    "sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                },
            },
            "main_graph_mqr4_v2": {"whole_token_capability": False},
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        log = root / "run.log"
        lines = [
            f"QWEN25_STATIC_FULL_CMODEL_SEQUENCE position={i} input=1 "
            f"output=2 commands=3 cycles=40000000"
            for i in range(31)
        ]
        lines += [
            "QWEN25_STATIC_FULL_CMODEL_GENERATED index=0 token=7",
            "QWEN25_STATIC_FULL_CMODEL_GENERATED index=1 token=8",
        ]
        log.write_text("\n".join(lines))
        return root, log

    def test_promotes_only_multitoken_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact, log = self._artifact(Path(directory))
            proof = promote(
                artifact, log, expected_generated_tokens=[7, 8],
                minimum_prompt_positions=30,
            )
            manifest = json.loads((artifact / "manifest.json").read_text())
            self.assertEqual(proof["position_count"], 31)
            self.assertTrue(manifest["whole_token_executable"])
            self.assertFalse(manifest["structural_compile_only"])

    def test_rejects_wrong_autoregressive_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact, log = self._artifact(Path(directory))
            with self.assertRaises(PromotionError):
                promote(artifact, log, expected_generated_tokens=[7, 9])


if __name__ == "__main__":
    unittest.main()
