"""Focused contract tests for the optional LFM2 bare-metal position stream."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler" / "tvm_backend"))

import lfm2_soc_decode_runner as runner
import lfm2_static_position_package as package


AREF = 1 << 24
CHECKER = ROOT / "soc" / "tools" / "lfm2_static_position_app_contract.py"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _token_artifact(position: int, command: bytes, state: bytes) -> dict[str, object]:
    return {
        "format": "lfm2_static_decode_token_cmd128_v1",
        "artifact_kind": "lfm2_static_decode_token_cmd128",
        "file": f"command-p{position}.bin",
        "position": position,
        "valid_tokens": position + 1,
        "command_count": len(command) // 16,
        "command_bytes": len(command),
        "sha256": _sha256(command),
        "input_token_l1_address": 0,
        "output_token_l1_address": 0x9E000,
        "runtime_cpu_bytes_per_token": 8,
        "runtime_cpu_scalar_token_bytes_per_token": 4,
        "runtime_cpu_scalar_result_bytes_per_token": 4,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "runtime_cpu_float_math": False,
        "runtime_cpu_floating_point_math": False,
        "fixed_position": True,
        "persistent_long_context_deployment_ready": False,
        "whole_token_executable": True,
        "shortconv_l1_state_init_required": True,
        "effective_final_weight_window": 0,
        "shortconv_l1_state_init_artifact": {
            "artifact_kind": "lfm2_static_decode_state_init_cmd128",
            "file": "state-init.bin",
            "bytes": len(state),
            "command_bytes": len(state),
            "command_count": len(state) // 16,
            "sha256": _sha256(state),
        },
    }


def _layout(base: int) -> dict[str, object]:
    return {
        "format": "lfm2_soc_ddr_layout_v1",
        # KV starts at 5*AREF but still owns a complete static 16 MiB window.
        "m_axi": {"base": base, "limit": base + 6 * AREF + 0x3000},
        "command": {"address": base, "bytes": 32, "file": "command-p0.bin"},
        "regions": {
            "input": {
                "address": base + AREF,
                "bytes": 17,
                "file": "embedding.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "weight": {
                "address": base + 2 * AREF,
                "bytes": 23,
                "file": "weights.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "work": {
                "address": base + 3 * AREF,
                "bytes": AREF,
                "file": None,
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "output": {
                "address": base + 4 * AREF,
                "bytes": AREF,
                "file": None,
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
            "kv": {
                "address": base + 5 * AREF,
                "bytes": 29,
                "file": "kv.bin",
                "aref_window_bytes": AREF,
                "static_aref_base_ref": 0,
            },
        },
        "tokenizer": {
            "address": base + 5 * AREF + 0x1000,
            "bytes": 31,
            "file": "tokenizer.bin",
        },
        "l1_state_init_program": {
            "address": base + 5 * AREF + 0x2000,
            "bytes": 32,
            "command_count": 2,
            "file": "state-init.bin",
        },
        "initial_token_id": 1,
        "maximum_new_tokens": 1,
    }


class LFM2StaticPositionAppContractTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path, Path]:
        payloads = {
            "embedding.bin": b"E" * 17,
            "weights.bin": b"W" * 23,
            "kv.bin": b"K" * 29,
            "tokenizer.bin": b"T" * 31,
            "state-init.bin": b"S" * 32,
        }
        for name, payload in payloads.items():
            (root / name).write_bytes(payload)
        state = payloads["state-init.bin"]
        commands = [b"A" * 32, b"B" * 48]
        documents = []
        for position, command in enumerate(commands):
            (root / f"command-p{position}.bin").write_bytes(command)
            artifact = _token_artifact(position, command, state)
            document = {
                "deployment_artifacts": {
                    "command": artifact,
                    "embedding": {
                        "file": "embedding.bin",
                        "bytes": len(payloads["embedding.bin"]),
                        "sha256": _sha256(payloads["embedding.bin"]),
                    },
                    "weight": {
                        "file": "weights.bin",
                        "bytes": len(payloads["weights.bin"]),
                        "sha256": _sha256(payloads["weights.bin"]),
                    },
                    "kv_rope": {
                        "file": "kv.bin",
                        "bytes": len(payloads["kv.bin"]),
                        "sha256": _sha256(payloads["kv.bin"]),
                    },
                    "tokenizer": {
                        "file": "tokenizer.bin",
                        "bytes": len(payloads["tokenizer.bin"]),
                        "sha256": _sha256(payloads["tokenizer.bin"]),
                    },
                },
                "static_decode_token_artifact": artifact,
                "static_decode_state_init_artifact": {
                    "artifact_kind": "lfm2_static_decode_state_init_cmd128",
                    "file": "state-init.bin",
                    "bytes": len(state),
                    "command_bytes": len(state),
                    "command_count": len(state) // 16,
                    "sha256": _sha256(state),
                },
            }
            path = root / f"variant-p{position}.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            documents.append((path, document))
        layout_path = root / "layout.json"
        layout_path.write_text(json.dumps(_layout(0x1000000000)), encoding="utf-8")
        generated = root / "runner"
        runner.write_soc_decode_runner(
            documents[0][1], generated, package_layout=_layout(0x1000000000)
        )
        selector = root / "selector"
        manifest = root / "positions.json"
        package.create_bounded_position_package(
            shared_plan_path=documents[0][0],
            shared_ddr_layout_path=layout_path,
            variant_paths=[documents[0][0], documents[1][0]],
            command_bank_path=root / "commands.bin",
            manifest_path=manifest,
            controller_output_dir=selector,
        )
        return (
            manifest,
            layout_path,
            selector / package.CONTROLLER_HEADER,
            selector / package.CONTROLLER_SOURCE,
            generated / runner.RUNNER_HEADER,
        )

    @staticmethod
    def _run_checker(
        manifest: Path, layout: Path, selector_header: Path,
        selector_source: Path, runner_header: Path,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                "--manifest",
                str(manifest),
                "--selector-header",
                str(selector_header),
                "--selector-source",
                str(selector_source),
                "--layout",
                str(layout),
                "--runner-header",
                str(runner_header),
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_accepts_complete_position_zero_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(Path(temporary))
            completed = self._run_checker(*fixture)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("positions=0..1", completed.stdout)

    def test_rejects_selector_from_another_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = self._fixture(Path(temporary))
            selector_header = fixture[2]
            selector_header.write_text(
                selector_header.read_text(encoding="ascii").replace(
                    "#define LFM2_350M_STATIC_POSITION_LAST UINT32_C(1)",
                    "#define LFM2_350M_STATIC_POSITION_LAST UINT32_C(2)",
                ),
                encoding="ascii",
            )
            completed = self._run_checker(*fixture)
            self.assertEqual(completed.returncode, 2)
            self.assertIn("selector last position", completed.stderr)

    def test_rejects_changed_command_bank(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = self._fixture(root)
            command_bank = root / "commands.bin"
            contents = bytearray(command_bank.read_bytes())
            contents[0] ^= 1
            command_bank.write_bytes(contents)
            completed = self._run_checker(*fixture)
            self.assertEqual(completed.returncode, 2)
            self.assertIn("command-bank SHA-256", completed.stderr)


if __name__ == "__main__":
    unittest.main()
