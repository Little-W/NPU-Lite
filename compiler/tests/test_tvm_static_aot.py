from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


COMPILER = Path(__file__).resolve().parents[1]
REPOSITORY = COMPILER.parent
sys.path.insert(0, str(COMPILER / "tvm_backend"))
sys.path.insert(0, str(COMPILER / "traditional"))

import tvm_relax_backend
import tvm_aot_compiler
import tvm_static_aot_compiler

try:
    import numpy as np
    import tvm
    from tvm import relax

    TVM_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as error:
    np = None
    tvm = None
    relax = None
    TVM_IMPORT_ERROR = error


WEIGHT = [2, -1, 3, 0, -4, 5, 1, 2, 6, 2, -3, 4]
BIAS = [101, -202, 303, -404, 505, -606, 707, -808]


def _int8_matmul_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_projection",
        },
        "inputs": [
            {"name": "input", "shape": [2, 3], "dtype": "int8"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [3, 4],
                "dtype": "int8",
                "data": WEIGHT,
            }
        ],
        "nodes": [
            {
                "name": "projection",
                "composite": "transformer_npu.matmul",
                "op": "relax.matmul",
                "inputs": ["input", "weight"],
                "outputs": [
                    {
                        "name": "projected",
                        "shape": [2, 4],
                        "dtype": "int32",
                    }
                ],
                "attrs": {"out_dtype": "int32", "output_shift": 0},
            }
        ],
        "outputs": [
            {
                "name": "projected",
                "shape": [2, 4],
                "dtype": "int32",
            }
        ],
    }


def _bias_bytes() -> bytes:
    return b"".join(
        value.to_bytes(4, "little", signed=True) for value in BIAS
    )


class TvmStaticAotTests(unittest.TestCase):
    def test_generated_npu_steps_share_one_aligned_arena(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "generated_chain",
            "entry_symbol": "generated_chain_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "intermediate",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "workspace",
                },
                {
                    "id": "output",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "npu",
                    "symbol": "legacy_segment_0",
                    "generated_symbol": "generated_segment_0",
                    "npu_workspace_bytes": 1024,
                    "inputs": ["input"],
                    "outputs": ["intermediate"],
                },
                {
                    "kind": "npu",
                    "symbol": "legacy_segment_1",
                    "generated_symbol": "generated_segment_1",
                    "npu_workspace_bytes": 2048,
                    "inputs": ["intermediate"],
                    "outputs": ["output"],
                },
            ],
        }
        plan = tvm_static_aot_compiler.validate_static_plan(document)
        self.assertTrue(plan.has_generated_npu)
        self.assertEqual(plan.workspace_alignment, 256)
        self.assertEqual(plan.steps[0].npu_workspace_offset, 256)
        self.assertEqual(plan.steps[1].npu_workspace_offset, 256)
        self.assertEqual(plan.workspace_bytes, 2304)
        source = tvm_static_aot_compiler.build_generated_static_aot_source(
            "generated_chain", plan
        ).decode("ascii")
        self.assertIn("generated_chain_run_generated", source)
        self.assertIn("generated_segment_0", source)
        self.assertIn("generated_segment_1", source)
        self.assertNotIn("generated_chain_run_generated_init", source)
        self.assertNotIn("DLTensor", source)
        self.assertNotIn("npu_tvm_runtime", source)

    def test_generated_entry_emits_device_dma_with_explicit_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            artifact = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_dir,
                emit_raw=False,
                embed_artifacts=False,
            )(
                _int8_matmul_description(),
                {"array_rows": 16, "array_cols": 16},
            )
            source = (
                output_dir / f"{artifact['artifact_key']}.generated_entry.c"
            ).read_text(encoding="ascii")

        self.assertIn("resolve_physical_address", source)
        self.assertIn("NPU_DRV_OPCODE_DMA_COPY_1D", source)
        self.assertIn("NPU_DRV_OPCODE_DMA_FILL", source)
        self.assertIn("NPU_DRV_ENOTSUP", source)
        self.assertIn("_copy_or_fallback", source)
        self.assertIn("_fill_or_fallback", source)
        self.assertNotIn("npu_tvm_runtime", source)

    def test_generated_copy_step_uses_platform_memory_operation(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "generated_copy",
            "entry_symbol": "generated_copy_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [16],
                    "dtype": "int8",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "staged",
                    "shape": [16],
                    "dtype": "int8",
                    "storage": "workspace",
                },
                {
                    "id": "output",
                    "shape": [16],
                    "dtype": "int8",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "copy",
                    "inputs": ["input"],
                    "outputs": ["staged"],
                },
                {
                    "kind": "npu",
                    "symbol": "legacy_segment",
                    "generated_symbol": "generated_segment",
                    "npu_workspace_bytes": 256,
                    "inputs": ["staged"],
                    "outputs": ["output"],
                },
            ],
        }
        plan = tvm_static_aot_compiler.validate_static_plan(document)
        source = tvm_static_aot_compiler.build_generated_static_aot_source(
            "generated_copy", plan
        ).decode("ascii")
        self.assertIn("platform->copy_memory(", source)
        self.assertIn("platform->memory_context", source)
        self.assertNotIn("memcpy", source)

    def test_int4_plan_uses_byte_aligned_rows(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "int4_copy",
            "entry_symbol": "int4_copy_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [2, 3],
                    "dtype": "int4",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "output",
                    "shape": [2, 3],
                    "dtype": "int4",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [{"kind": "copy", "inputs": ["input"], "outputs": ["output"]}],
        }
        plan = tvm_static_aot_compiler.validate_static_plan(document)
        self.assertEqual(plan.inputs[0].byte_count, 4)
        source = tvm_static_aot_compiler.build_static_aot_source(
            "int4_copy", plan
        ).decode("ascii")
        self.assertIn("memcpy(outputs[0u].data, inputs[0u].data, 4u)", source)

    def test_plan_validation_and_source(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "copy_model",
            "entry_symbol": "copy_model_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [2, 3],
                    "dtype": "float32",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "output",
                    "shape": [2, 3],
                    "dtype": "float32",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "copy",
                    "inputs": ["input"],
                    "outputs": ["output"],
                }
            ],
        }
        plan = tvm_static_aot_compiler.validate_static_plan(document)
        self.assertEqual(plan.workspace_bytes, 0)
        source = tvm_static_aot_compiler.build_static_aot_source(
            "copy_model", plan
        ).decode("ascii")
        self.assertIn("copy_model_run(", source)
        self.assertIn(
            "memcpy(outputs[0u].data, inputs[0u].data, 24u)",
            source,
        )
        self.assertNotIn("TVMFFI", source)
        self.assertNotIn("VirtualMachine", source)
        self.assertNotIn("< 0u", source)
        self.assertNotIn("npu_tvm_runtime.h", source)

        c_compiler = shutil.which("cc")
        if c_compiler is not None:
            with tempfile.TemporaryDirectory() as temporary:
                output_dir = Path(temporary)
                (output_dir / "copy_model_static_aot.h").write_bytes(
                    tvm_static_aot_compiler.build_static_aot_header(
                        "copy_model", plan
                    )
                )
                source_path = output_dir / "copy_model.c"
                source_path.write_text(source, encoding="ascii")
                subprocess.run(
                    [
                        c_compiler,
                        "-std=c11",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wtype-limits",
                        "-I",
                        str(output_dir),
                        "-c",
                        str(source_path),
                        "-o",
                        str(output_dir / "copy_model.o"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

    def test_constant_source_is_typed_and_handles_signed_minimum(self) -> None:
        values = (-2147483648, -1, 0, 2147483647)
        data = b"".join(
            value.to_bytes(4, "little", signed=True) for value in values
        )
        document = {
            "format_version": 1,
            "model_name": "constant_model",
            "entry_symbol": "constant_model_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [4],
                    "dtype": "int32",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "constant",
                    "shape": [4],
                    "dtype": "int32",
                    "storage": "constant",
                    "data_hex": data.hex(),
                },
                {
                    "id": "output",
                    "shape": [4],
                    "dtype": "int32",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "cpu",
                    "symbol": "add_constant",
                    "inputs": ["input", "constant"],
                    "outputs": ["output"],
                }
            ],
        }
        source = tvm_static_aot_compiler.build_static_aot_source(
            "constant_model",
            tvm_static_aot_compiler.validate_static_plan(document),
        ).decode("ascii")
        self.assertIn("static const int32_t", source)
        self.assertIn(
            "(-INT32_C(2147483647) - INT32_C(1))",
            source,
        )
        self.assertNotIn("static const uint8_t", source)

    def test_rejects_nonfinite_float_constant(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "bad_float",
            "entry_symbol": "bad_float_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [1],
                    "dtype": "float32",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "constant",
                    "shape": [1],
                    "dtype": "float32",
                    "storage": "constant",
                    "data_hex": "0000807f",
                },
                {
                    "id": "output",
                    "shape": [1],
                    "dtype": "float32",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "copy",
                    "inputs": ["input"],
                    "outputs": ["output"],
                }
            ],
        }
        with self.assertRaisesRegex(
            tvm_static_aot_compiler.StaticAotError,
            "finite values",
        ):
            tvm_static_aot_compiler.validate_static_plan(document)

    def test_rejects_model_and_step_symbol_collisions(self) -> None:
        base = {
            "format_version": 1,
            "model_name": "collision",
            "entry_symbol": "same_symbol",
            "tensors": [
                {
                    "id": "input",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "output",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "cpu",
                    "symbol": "same_symbol",
                    "inputs": ["input"],
                    "outputs": ["output"],
                }
            ],
        }
        with self.assertRaisesRegex(
            tvm_static_aot_compiler.StaticAotError,
            "conflicts with the model entry",
        ):
            tvm_static_aot_compiler.validate_static_plan(base)

    def test_stale_output_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            unrelated = output_dir / "keep.txt"
            unrelated.write_text("keep", encoding="ascii")
            stale_root = output_dir / "tvm_static_model.cpu_kernels.c"
            stale_root.write_text("stale", encoding="ascii")
            npu_dir = output_dir / "npu"
            npu_dir.mkdir()
            (npu_dir / "stale.c").write_text("stale", encoding="ascii")
            tvm_static_aot_compiler._clean_static_compile_outputs(output_dir)
            self.assertTrue(unrelated.is_file())
            self.assertFalse(stale_root.exists())
            self.assertFalse(npu_dir.exists())

    def test_rejects_read_before_produce(self) -> None:
        document = {
            "format_version": 1,
            "model_name": "invalid",
            "entry_symbol": "invalid_run",
            "tensors": [
                {
                    "id": "input",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "input",
                    "index": 0,
                },
                {
                    "id": "temporary",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "workspace",
                },
                {
                    "id": "output",
                    "shape": [1],
                    "dtype": "int8",
                    "storage": "output",
                    "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "copy",
                    "inputs": ["temporary"],
                    "outputs": ["output"],
                }
            ],
        }
        with self.assertRaisesRegex(
            tvm_static_aot_compiler.StaticAotError,
            "before it is available",
        ):
            tvm_static_aot_compiler.validate_static_plan(document)

    def test_rejects_cpu_dtypes_without_standalone_c_types(self) -> None:
        for dtype in ("float16", "bfloat16", "bool"):
            with self.subTest(dtype=dtype):
                document = {
                    "format_version": 1,
                    "model_name": "unsupported_dtype",
                    "entry_symbol": "unsupported_dtype_run",
                    "tensors": [
                        {
                            "id": "input",
                            "shape": [1],
                            "dtype": dtype,
                            "storage": "input",
                            "index": 0,
                        },
                        {
                            "id": "output",
                            "shape": [1],
                            "dtype": dtype,
                            "storage": "output",
                            "index": 0,
                        },
                    ],
                    "steps": [
                        {
                            "kind": "copy",
                            "inputs": ["input"],
                            "outputs": ["output"],
                        }
                    ],
                }
                with self.assertRaisesRegex(
                    tvm_static_aot_compiler.StaticAotError,
                    "unsupported static AOT dtype",
                ):
                    tvm_static_aot_compiler.validate_static_plan(
                        document
                    )

    def test_mixed_cpu_npu_package_runs_without_tvm_runtime(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [make, "-C", str(driver), "build/libnpu_driver.a"],
            check=True,
            capture_output=True,
            text=True,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            npu_dir = output_dir / "npu"
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=npu_dir,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(
                _int8_matmul_description(),
                {"array_rows": 16, "array_cols": 16},
            )
            document = {
                "format_version": 1,
                "model_name": "mixed_static",
                "entry_symbol": "mixed_static_run",
                "tensors": [
                    {
                        "id": "input",
                        "shape": [2, 3],
                        "dtype": "int8",
                        "storage": "input",
                        "index": 0,
                    },
                    {
                        "id": "projected",
                        "shape": [2, 4],
                        "dtype": "int32",
                        "storage": "workspace",
                    },
                    {
                        "id": "bias",
                        "shape": [2, 4],
                        "dtype": "int32",
                        "storage": "constant",
                        "data_hex": _bias_bytes().hex(),
                    },
                    {
                        "id": "output",
                        "shape": [2, 4],
                        "dtype": "int32",
                        "storage": "output",
                        "index": 0,
                    },
                ],
                "steps": [
                    {
                        "kind": "npu",
                        "symbol": artifact["entry_symbol"],
                        "generated_symbol": artifact[
                            "generated_entry_symbol"
                        ],
                        "npu_workspace_bytes": artifact[
                            "generated_workspace_bytes"
                        ],
                        "inputs": ["input"],
                        "outputs": ["projected"],
                    },
                    {
                        "kind": "cpu",
                        "symbol": "tvm_cpu_add_int32",
                        "inputs": ["projected", "bias"],
                        "outputs": ["output"],
                    },
                ],
            }
            cpu_source = """\
#include <stdint.h>

void tvm_cpu_add_int32(void *left_data, void *right_data, void *output_data)
{
    const int32_t *left = (const int32_t *)left_data;
    const int32_t *right = (const int32_t *)right_data;
    int32_t *output = (int32_t *)output_data;
    uint32_t index;
    for (index = 0u; index < 8u; ++index) {
        output[index] = left[index] + right[index];
    }
}
"""
            manifest = (
                tvm_static_aot_compiler.emit_static_aot_package(
                    document,
                    output_dir,
                    stem="mixed_static",
                    cpu_kernel_source=cpu_source,
                )
            )
            self.assertEqual(
                manifest["execution_mode"],
                "fixed_shape_straight_line_c",
            )
            self.assertIn(
                "libtvm_runtime",
                manifest["excluded_target_components"],
            )
            self.assertGreater(manifest["workspace_bytes"], 64)
            self.assertEqual(manifest["workspace_bytes"] % 256, 0)
            self.assertEqual(manifest["workspace_alignment"], 256)
            self.assertEqual(
                manifest["generated_entry_symbol"],
                "mixed_static_run_generated",
            )
            self.assertTrue(manifest["generated_persistent_session"])
            self.assertEqual(
                manifest["generated_init_symbol"],
                "mixed_static_run_generated_init",
            )
            self.assertEqual(
                manifest["generated_run_token_symbol"],
                "mixed_static_run_generated_run_token",
            )
            self.assertEqual(
                manifest["generated_deinit_symbol"],
                "mixed_static_run_generated_deinit",
            )
            self.assertIn(
                "npu_tvm_runtime for the generated entry",
                manifest["excluded_target_components"],
            )
            plan_document = json.loads(
                (
                    output_dir / "mixed_static.static_plan.json"
                ).read_text()
            )
            self.assertEqual(
                [step["kind"] for step in plan_document["steps"]],
                ["npu", "cpu"],
            )

            artifact_key = artifact["artifact_key"]
            sources = [
                COMPILER / "tests" / "tvm_static_aot_runner.c",
                output_dir / "mixed_static_model_static_aot.c",
                output_dir / "mixed_static.cpu_kernels.c",
                npu_dir / f"{artifact_key}_model.c",
                npu_dir / f"{artifact_key}.tvm_entry.c",
                common / "cmodel_driver_backend.c",
                COMPILER
                / "tests"
                / "tvm_mixed_host_cmodel_platform.c",
            ]
            runner = output_dir / "static_aot_runner"
            command = [
                c_compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fexcess-precision=standard",
                "-I",
                str(output_dir),
                "-I",
                str(npu_dir),
                "-I",
                str(driver / "include"),
                "-I",
                str(cmodel / "include"),
                "-I",
                str(common),
                *(str(source) for source in sources),
                str(driver / "build" / "libnpu_driver.a"),
                str(cmodel / "build" / "libnpu_cmodel.a"),
                "-lm",
                "-o",
                str(runner),
            ]
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "8/8 mixed CPU and NPU outputs correct",
                completed.stdout,
            )
            nm = shutil.which("nm")
            if nm is not None:
                undefined = subprocess.run(
                    [nm, "-u", str(runner)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertNotIn("TVM", undefined)
                self.assertNotIn("tvm_ffi", undefined)

            generated_runner = output_dir / "generated_static_aot_runner"
            generated_sources = [
                COMPILER / "tests" / "tvm_mixed_generated_aot_runner.c",
                output_dir / "mixed_static_generated.c",
                output_dir / "mixed_static.cpu_kernels.c",
                npu_dir / f"{artifact_key}_model.c",
                npu_dir / f"{artifact_key}.generated_entry.c",
                common / "cmodel_driver_backend.c",
                COMPILER / "tests" / "tvm_generated_cmodel_platform.c",
            ]
            generated_command = [
                c_compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fexcess-precision=standard",
                "-DNPU_GENERATED_DEVICE_DMA_MIN_BYTES=1",
                "-I",
                str(output_dir),
                "-I",
                str(npu_dir),
                "-I",
                str(driver / "include"),
                "-I",
                str(cmodel / "include"),
                "-I",
                str(common),
                *(str(source) for source in generated_sources),
                str(driver / "build" / "libnpu_driver.a"),
                str(cmodel / "build" / "libnpu_cmodel.a"),
                "-lm",
                "-o",
                str(generated_runner),
            ]
            subprocess.run(
                generated_command,
                check=True,
                capture_output=True,
                text=True,
            )
            generated_completed = subprocess.run(
                [str(generated_runner)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                generated_completed.returncode,
                0,
                generated_completed.stdout + generated_completed.stderr,
            )
            self.assertIn(
                "2/2 device-DMA and 1/1 fallback generated tokens correct",
                generated_completed.stdout,
            )
            if nm is not None:
                generated_undefined = subprocess.run(
                    [nm, "-u", str(generated_runner)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertNotIn("npu_tvm_runtime", generated_undefined)
                self.assertNotIn("TVM", generated_undefined)
                self.assertNotIn("tvm_ffi", generated_undefined)

            persistent_runner = output_dir / "persistent_generated_aot_runner"
            persistent_sources = [
                COMPILER / "tests" / "tvm_persistent_generated_aot_runner.c",
                npu_dir / f"{artifact_key}_model.c",
                npu_dir / f"{artifact_key}.generated_entry.c",
                common / "cmodel_driver_backend.c",
                COMPILER / "tests" / "tvm_generated_cmodel_platform.c",
            ]
            persistent_command = [
                c_compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fexcess-precision=standard",
                "-DNPU_GENERATED_DEVICE_DMA_MIN_BYTES=1",
                f"-DTEST_GENERATED_INIT_SYMBOL={artifact['generated_init_symbol']}",
                f"-DTEST_GENERATED_RUN_TOKEN_SYMBOL={artifact['generated_run_token_symbol']}",
                f"-DTEST_GENERATED_DEINIT_SYMBOL={artifact['generated_deinit_symbol']}",
                "-I",
                str(npu_dir),
                "-I",
                str(driver / "include"),
                "-I",
                str(cmodel / "include"),
                "-I",
                str(common),
                *(str(source) for source in persistent_sources),
                str(driver / "build" / "libnpu_driver.a"),
                str(cmodel / "build" / "libnpu_cmodel.a"),
                "-lm",
                "-o",
                str(persistent_runner),
            ]
            subprocess.run(
                persistent_command,
                check=True,
                capture_output=True,
                text=True,
            )
            persistent_completed = subprocess.run(
                [str(persistent_runner)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                persistent_completed.returncode,
                0,
                persistent_completed.stdout + persistent_completed.stderr,
            )
            self.assertIn(
                "2/2 persistent generated NPU tokens correct",
                persistent_completed.stdout,
            )


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmRealStaticAotTests(unittest.TestCase):
    def test_float_graph_is_int8_converted_by_default(self) -> None:
        assert np is not None
        assert tvm is not None
        assert relax is not None

        builder = relax.BlockBuilder()
        input_tensor = relax.Var(
            "input", relax.TensorType((2, 4), "float32")
        )
        weight = relax.const(
            np.asarray(
                [[1.0, 2.0], [3.0, -4.0], [5.0, 6.0], [-7.0, 8.0]],
                dtype="float32",
            )
        )
        with builder.function("main", [input_tensor]):
            with builder.dataflow():
                projected = builder.emit(
                    relax.op.matmul(input_tensor, weight),
                    name_hint="projected",
                )
                activated = builder.emit(
                    relax.op.sigmoid(projected), name_hint="activated"
                )
                activated = builder.emit_output(activated)
            builder.emit_func_output(activated)

        with tempfile.TemporaryDirectory() as temporary:
            temporary_dir = Path(temporary)
            input_path = temporary_dir / "float.relax.json"
            input_path.write_text(
                tvm.ir.save_json(builder.get()), encoding="utf-8"
            )
            profile_path = temporary_dir / "float.relax.calibration.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "tensors": {
                            "input": {"min": -2.0, "max": 2.0},
                            "projected": {"min": -32.0, "max": 32.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            output_dir = temporary_dir / "output"
            summary = tvm_aot_compiler.compile_relax_aot(
                input_path, output_dir
            )

            self.assertEqual(len(summary["npu_manifests"]), 1)
            self.assertTrue(summary["float_quantization"]["enabled"])
            self.assertEqual(
                summary["float_quantization"]["profile"],
                profile_path.name,
            )
            plan = json.loads(
                (output_dir / "tvm_static_model.static_plan.json").read_text()
            )
            self.assertEqual(
                [step["kind"] for step in plan["steps"]].count("npu"), 1
            )

    def test_large_softmax_and_rms_norm_externalize_cpu_temporaries(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        if c_compiler is None:
            self.skipTest("C compiler is unavailable")
        assert np is not None
        assert tvm is not None
        assert relax is not None

        shape = (32, 128)
        builder = relax.BlockBuilder()
        input_tensor = relax.Var(
            "input",
            relax.TensorType(shape, "float32"),
        )
        weight = relax.const(
            np.linspace(0.5, 1.5, shape[1], dtype="float32")
        )
        with builder.function("main", [input_tensor]):
            with builder.dataflow():
                probabilities = builder.emit(
                    relax.op.nn.softmax(input_tensor, axis=-1)
                )
                normalized = builder.emit(
                    relax.op.nn.rms_norm(
                        probabilities,
                        weight,
                        axes=-1,
                        epsilon=1e-5,
                    )
                )
                output = builder.emit_output(normalized)
            builder.emit_func_output(output)

        with tempfile.TemporaryDirectory() as temporary:
            temporary_dir = Path(temporary)
            input_path = temporary_dir / "large_cpu.relax.json"
            input_path.write_text(
                tvm.ir.save_json(builder.get()),
                encoding="utf-8",
            )
            output_dir = temporary_dir / "output"
            summary = tvm_aot_compiler.compile_relax_aot(
                input_path,
                output_dir,
                quantize_float=False,
            )
            self.assertEqual(summary["npu_manifests"], [])
            plan = json.loads(
                (
                    output_dir
                    / "tvm_static_model.static_plan.json"
                ).read_text()
            )
            self.assertEqual(
                [step["kind"] for step in plan["steps"]],
                ["cpu", "cpu"],
            )
            scratch_tensors = [
                tensor
                for tensor in plan["tensors"]
                if tensor["storage"] == "workspace"
                and "scratch" in tensor["id"]
            ]
            self.assertGreaterEqual(len(scratch_tensors), 4)
            self.assertGreater(plan["workspace_bytes"], 16384)
            cpu_source = (
                output_dir / "tvm_static_model.cpu_kernels.c"
            ).read_text()
            self.assertNotIn("TVMBackendAllocWorkspace", cpu_source)
            self.assertNotIn("TVMBackendFreeWorkspace", cpu_source)

            runner = temporary_dir / "large_cpu_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-I",
                    str(output_dir),
                    str(
                        COMPILER
                        / "tests"
                        / "tvm_large_cpu_static_aot_runner.c"
                    ),
                    str(
                        output_dir
                        / "tvm_static_model_static_aot.c"
                    ),
                    str(
                        output_dir
                        / "tvm_static_model.cpu_kernels.c"
                    ),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "4096/4096 large CPU outputs correct",
                completed.stdout,
            )

    def test_real_relax_cpu_source_and_npu_package_run_together(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")
        assert np is not None
        assert tvm is not None
        assert relax is not None
        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [make, "-C", str(driver), "build/libnpu_driver.a"],
            check=True,
            capture_output=True,
            text=True,
        )

        builder = relax.BlockBuilder()
        input_tensor = relax.Var(
            "input",
            relax.TensorType((2, 3), "int8"),
        )
        weight = relax.const(
            np.asarray(WEIGHT, dtype="int8").reshape(3, 4)
        )
        bias = relax.const(
            np.asarray(BIAS, dtype="int32").reshape(2, 4)
        )
        with builder.function("main", [input_tensor]):
            with builder.dataflow():
                projected = builder.emit(
                    relax.op.matmul(
                        input_tensor,
                        weight,
                        out_dtype="int32",
                    )
                )
                biased = builder.emit(
                    relax.op.add(projected, bias)
                )
                output = builder.emit_output(biased)
            builder.emit_func_output(output)

        with tempfile.TemporaryDirectory() as temporary:
            temporary_dir = Path(temporary)
            input_path = temporary_dir / "mixed.relax.json"
            input_path.write_text(
                tvm.ir.save_json(builder.get()),
                encoding="utf-8",
            )
            output_dir = temporary_dir / "output"
            summary = tvm_aot_compiler.compile_relax_aot(
                input_path,
                output_dir,
                target_options={
                    "array_rows": 16,
                    "array_cols": 16,
                },
            )
            self.assertFalse(summary["target_uses_relax_vm"])
            self.assertFalse(summary["target_uses_libtvm_runtime"])
            self.assertEqual(len(summary["npu_manifests"]), 1)
            plan = json.loads(
                (
                    output_dir
                    / "tvm_static_model.static_plan.json"
                ).read_text()
            )
            self.assertEqual(
                [step["kind"] for step in plan["steps"]],
                ["npu", "cpu"],
            )
            cpu_source = (
                output_dir / "tvm_static_model.cpu_kernels.c"
            ).read_text()
            self.assertIn("TVM_DLL void add(", cpu_source)
            self.assertNotIn("TVMFFI", cpu_source)
            self.assertNotIn("TVMBackend", cpu_source)

            npu_dir = output_dir / "npu"
            model_sources = list(npu_dir.glob("*_model.c"))
            entry_sources = list(npu_dir.glob("*.tvm_entry.c"))
            generated_entry_sources = list(
                npu_dir.glob("*.generated_entry.c")
            )
            self.assertEqual(len(model_sources), 1)
            self.assertEqual(len(entry_sources), 1)
            self.assertEqual(len(generated_entry_sources), 1)
            runner = temporary_dir / "real_static_aot_runner"
            command = [
                c_compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fexcess-precision=standard",
                "-I",
                str(output_dir),
                "-I",
                str(npu_dir),
                "-I",
                str(driver / "include"),
                "-I",
                str(cmodel / "include"),
                "-I",
                str(common),
                str(
                    COMPILER
                    / "tests"
                    / "tvm_real_static_aot_runner.c"
                ),
                str(
                    output_dir
                    / "tvm_static_model_static_aot.c"
                ),
                str(
                    output_dir
                    / "tvm_static_model.cpu_kernels.c"
                ),
                str(model_sources[0]),
                str(entry_sources[0]),
                str(common / "cmodel_driver_backend.c"),
                str(
                    COMPILER
                    / "tests"
                    / "tvm_mixed_host_cmodel_platform.c"
                ),
                str(driver / "build" / "libnpu_driver.a"),
                str(cmodel / "build" / "libnpu_cmodel.a"),
                "-lm",
                "-o",
                str(runner),
            ]
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                "8/8 mixed outputs correct",
                completed.stdout,
            )
            nm = shutil.which("nm")
            if nm is not None:
                undefined = subprocess.run(
                    [nm, "-u", str(runner)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertNotIn("TVM", undefined)
                self.assertNotIn("tvm_ffi", undefined)

            generated_runner = temporary_dir / "real_generated_aot_runner"
            generated_command = [
                c_compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fexcess-precision=standard",
                "-I",
                str(output_dir),
                "-I",
                str(npu_dir),
                "-I",
                str(driver / "include"),
                "-I",
                str(cmodel / "include"),
                "-I",
                str(common),
                str(
                    COMPILER
                    / "tests"
                    / "tvm_real_generated_aot_runner.c"
                ),
                str(output_dir / "tvm_static_model_generated.c"),
                str(output_dir / "tvm_static_model.cpu_kernels.c"),
                str(model_sources[0]),
                str(generated_entry_sources[0]),
                str(common / "cmodel_driver_backend.c"),
                str(
                    COMPILER
                    / "tests"
                    / "tvm_generated_cmodel_platform.c"
                ),
                str(driver / "build" / "libnpu_driver.a"),
                str(cmodel / "build" / "libnpu_cmodel.a"),
                "-lm",
                "-o",
                str(generated_runner),
            ]
            subprocess.run(
                generated_command,
                check=True,
                capture_output=True,
                text=True,
            )
            generated_completed = subprocess.run(
                [str(generated_runner)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                generated_completed.returncode,
                0,
                generated_completed.stdout + generated_completed.stderr,
            )
            self.assertIn(
                "8/8 mixed outputs correct",
                generated_completed.stdout,
            )
            if nm is not None:
                generated_undefined = subprocess.run(
                    [nm, "-u", str(generated_runner)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                self.assertNotIn("npu_tvm_runtime", generated_undefined)
                self.assertNotIn("TVM", generated_undefined)
                self.assertNotIn("tvm_ffi", generated_undefined)


if __name__ == "__main__":
    unittest.main()
