"""Focused tests for bounded LFM2 fixed-position command packages."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import lfm2_static_position_package as package


AREF = 1 << 24


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


def _shared_layout(base: int) -> dict[str, object]:
    return {
        "format": "lfm2_soc_ddr_layout_v1",
        "m_axi": {"base": base, "limit": base + 5 * AREF + 0x3000},
        "command": {"address": base, "bytes": 32, "file": "legacy-command.bin"},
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
    }


def _token_artifact(
    position: int,
    command: bytes,
    state: bytes,
    *,
    effective_final_weight_window: int = 0,
) -> dict[str, object]:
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
        "effective_final_weight_window": effective_final_weight_window,
        "shortconv_l1_state_init_required": True,
        "shortconv_l1_state_init_artifact": {
            "artifact_kind": "lfm2_static_decode_state_init_cmd128",
            "file": "state-init.bin",
            "bytes": len(state),
            "command_bytes": len(state),
            "command_count": len(state) // 16,
            "sha256": _sha256(state),
        },
    }


class LFM2StaticPositionPackageTests(unittest.TestCase):
    def _fixture(self, directory: Path) -> tuple[Path, Path, list[Path], list[bytes]]:
        base = 0x1000000000
        shared_payloads = {
            "embedding.bin": b"E" * 17,
            "weights.bin": b"W" * 23,
            "kv.bin": b"K" * 29,
            "tokenizer.bin": b"T" * 31,
            "state-init.bin": b"S" * 32,
            "legacy-command.bin": b"L" * 32,
        }
        for name, payload in shared_payloads.items():
            _write(directory / name, payload)
        state = shared_payloads["state-init.bin"]
        commands = [b"A" * 32, b"B" * 48, b"C" * 64]
        shared_records = {
            "embedding": {"file": "embedding.bin", "bytes": 17, "sha256": _sha256(shared_payloads["embedding.bin"])},
            "weight": {"file": "weights.bin", "bytes": 23, "sha256": _sha256(shared_payloads["weights.bin"])},
            "kv_rope": {"file": "kv.bin", "bytes": 29, "sha256": _sha256(shared_payloads["kv.bin"])},
            # Existing T17 export plans omit only this legacy digest.  The
            # package must derive and record it rather than weakening the
            # data-plane sharing check.
            "tokenizer": {"file": "tokenizer.bin", "bytes": 31},
        }
        variants: list[Path] = []
        for position, command in enumerate(commands):
            _write(directory / f"command-p{position}.bin", command)
            document = {
                "deployment_artifacts": {**shared_records, "command": _token_artifact(position, command, state)},
                "static_decode_token_artifact": _token_artifact(position, command, state),
                "static_decode_state_init_artifact": {
                    "artifact_kind": "lfm2_static_decode_state_init_cmd128",
                    "file": "state-init.bin",
                    "bytes": 32,
                    "command_bytes": 32,
                    "command_count": 2,
                    "sha256": _sha256(state),
                },
            }
            path = directory / f"variant-p{position}.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            variants.append(path)
        layout_path = directory / "layout.json"
        layout_path.write_text(json.dumps(_shared_layout(base)), encoding="utf-8")
        return variants[0], layout_path, variants, commands

    def test_packages_contiguous_positions_and_generates_selector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared_plan, layout, variants, commands = self._fixture(root)
            manifest = root / "package.json"
            command_bank = root / "position-commands.bin"
            controller_dir = root / "generated"
            document = package.create_bounded_position_package(
                shared_plan_path=shared_plan,
                shared_ddr_layout_path=layout,
                variant_paths=variants,
                command_bank_path=command_bank,
                manifest_path=manifest,
                controller_output_dir=controller_dir,
            )

            self.assertEqual(document["format"], package.PACKAGE_FORMAT)
            self.assertEqual(document["bounded_position_range"]["first"], 0)
            self.assertEqual(document["bounded_position_range"]["last"], 2)
            self.assertEqual(command_bank.read_bytes(), b"".join(commands))
            self.assertEqual(document["command_bank"]["bytes"], sum(map(len, commands)))
            self.assertEqual(document["storage"]["command_payload_bytes"], sum(map(len, commands)))
            self.assertEqual(document["storage"]["command_padding_bytes"], 0)
            self.assertEqual(len(document["storage"]["variants"]), 3)
            self.assertEqual(
                document["runtime"]["weight_window_session_contract"],
                {
                    "initial_weight_window": 0,
                    "required_effective_final_weight_window": 0,
                    "postcondition": (
                        "every position program restores weight window 0 before "
                        "the next persistent-session launch"
                    ),
                    "selector_resets_weight_window_between_tokens": False,
                },
            )
            self.assertTrue(
                all(
                    variant["effective_final_weight_window"] == 0
                    for variant in document["variants"]
                )
            )
            self.assertEqual(
                document["shared_artifacts"]["embedding"]["physical_address"],
                0x1000000000 + AREF,
            )
            self.assertEqual(
                document["shared_artifacts"]["tokenizer"]["sha256"],
                _sha256(b"T" * 31),
            )
            first = package.select_position_variant(document, 0)
            second = package.select_position_variant(document, 1)
            self.assertEqual(second["program_physical_address"] - first["program_physical_address"], len(commands[0]))
            with self.assertRaisesRegex(package.LFM2StaticPositionPackageError, "outside"):
                package.select_position_variant(document, 3)
            self.assertGreater(
                document["ddr"]["extended_m_axi_limit"],
                document["ddr"]["shared_layout"]["shared_m_axi_limit"],
            )

            self.assertTrue((controller_dir / package.CONTROLLER_HEADER).is_file())
            source = controller_dir / package.CONTROLLER_SOURCE
            self.assertTrue(source.is_file())
            self.assertIn("npu_drv_program_launch", source.read_text(encoding="ascii"))
            self.assertIn("l1_state_initialized", source.read_text(encoding="ascii"))
            self._compile_generated_selector(controller_dir, root)

    def test_rejects_missing_position_in_bounded_range(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared_plan, layout, variants, _ = self._fixture(root)
            with self.assertRaisesRegex(package.LFM2StaticPositionPackageError, "contiguous"):
                package.create_bounded_position_package(
                    shared_plan_path=shared_plan,
                    shared_ddr_layout_path=layout,
                    variant_paths=(variants[0], variants[2]),
                    command_bank_path=root / "bank.bin",
                    manifest_path=root / "package.json",
                )

    def test_rejects_variant_that_does_not_restore_weight_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared_plan, layout, variants, _ = self._fixture(root)
            document = json.loads(variants[1].read_text(encoding="utf-8"))
            document["static_decode_token_artifact"][
                "effective_final_weight_window"
            ] = 15
            variants[1].write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(
                package.LFM2StaticPositionPackageError,
                "effective_final_weight_window to 0",
            ):
                package.create_bounded_position_package(
                    shared_plan_path=shared_plan,
                    shared_ddr_layout_path=layout,
                    variant_paths=variants,
                    command_bank_path=root / "bank.bin",
                    manifest_path=root / "package.json",
                )

    def _compile_generated_selector(self, generated: Path, root: Path) -> None:
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("C compiler is unavailable")
        # The selector deliberately depends only on the public session fields
        # generated by the existing SoC runner.  This stub checks that contract
        # against the real npu_driver.h without building a full bare-metal ELF.
        (generated / "lfm2_350m_decode_soc_runner.h").write_text(
            "#ifndef LFM2_350M_DECODE_SOC_RUNNER_H\n"
            "#define LFM2_350M_DECODE_SOC_RUNNER_H\n"
            "#include \"npu_driver.h\"\n"
            "typedef struct { npu_driver_t *driver; unsigned int poll_limit; "
            "unsigned long long m_axi_address_base; unsigned long long m_axi_address_limit; } "
            "lfm2_350m_decode_soc_config_t;\n"
            "typedef struct { lfm2_350m_decode_soc_config_t config; unsigned int poll_limit; "
            "unsigned char core_started; unsigned char l1_state_initialized; } "
            "lfm2_350m_decode_soc_session_t;\n"
            "#endif\n",
            encoding="ascii",
        )
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-I",
                str(ROOT.parent / "driver/include"),
                "-I",
                str(generated),
                "-c",
                str(generated / package.CONTROLLER_SOURCE),
                "-o",
                str(root / "selector.o"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )


if __name__ == "__main__":
    unittest.main()
