from __future__ import annotations

import ctypes
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
REPOSITORY = COMPILER.parent
sys.path.insert(0, str(COMPILER / "tvm_backend"))
sys.path.insert(0, str(COMPILER / "traditional"))

import tvm_relax_backend


try:
    import tvm
    from tvm import relax
    from tvm.relax.backend.contrib.transformer_npu import (
        partition_for_transformer_npu,
        set_artifact_callback,
    )

    TVM_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as error:
    tvm = None
    relax = None
    partition_for_transformer_npu = None
    set_artifact_callback = None
    TVM_IMPORT_ERROR = error


INPUT = np.array(
    [
        [7, -3, 2],
        [-5, 4, 9],
    ],
    dtype=np.int8,
)
WEIGHT = np.array(
    [
        [2, -1, 3, 0],
        [-4, 5, 1, 2],
        [6, 2, -3, 4],
    ],
    dtype=np.int8,
)
BIAS = np.array(
    [
        [101, -202, 303, -404],
        [505, -606, 707, -808],
    ],
    dtype=np.int32,
)
ADDEND = np.array(
    [
        [127, -128, 126],
        [127, -128, 125],
    ],
    dtype=np.int8,
)


def _build_mixed_module():
    builder = relax.BlockBuilder()
    input_tensor = relax.Var(
        "input",
        relax.TensorType((2, 3), "int8"),
    )
    addend = relax.Var(
        "addend",
        relax.TensorType((2, 3), "int8"),
    )
    weight = relax.const(WEIGHT)
    bias = relax.const(BIAS)
    with builder.function("main", [input_tensor, addend]):
        with builder.dataflow():
            projected = builder.emit(
                relax.op.matmul(
                    input_tensor,
                    weight,
                    out_dtype="int32",
                )
            )
            biased = builder.emit(relax.op.add(projected, bias))
            saturated = builder.emit(relax.op.add(input_tensor, addend))
            output = builder.emit_output(relax.Tuple([biased, saturated]))
        builder.emit_func_output(output)
    return builder.get()


def _run_command(command: list[str]) -> None:
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        output = (error.stdout or "") + (error.stderr or "")
        raise RuntimeError(
            f"command failed: {shlex.join(command)}\n{output}"
        ) from error


def _tvm_runtime_libraries() -> list[Path]:
    return [Path(tvm.libinfo.find_libtvm_runtime()).resolve()]


def _make_joint_fcompile(
    c_compiler: str,
    cxx_compiler: str,
    object_directory: Path,
    runtime_libraries: list[Path],
):
    object_directory.mkdir(parents=True, exist_ok=True)

    def fcompile(
        output: str,
        inputs: list[str],
        options: list[str] | tuple[str, ...] | str | None = None,
    ) -> None:
        if options is None:
            compile_options: list[str] = []
        elif isinstance(options, str):
            compile_options = [options]
        else:
            compile_options = list(options)

        objects: list[str] = []
        for index, input_name in enumerate(inputs):
            input_path = Path(input_name)
            suffix = input_path.suffix.lower()
            if suffix == ".c":
                # TVM's C target may emit an empty translation unit as a
                # single semicolon when no host PrimFunc is needed.  It is
                # valid input for TVM's build pipeline but GCC -pedantic
                # rejects it as a top-level statement.
                if input_path.read_text(encoding="utf-8").strip() in {
                    "",
                    ";",
                }:
                    continue
                object_path = (
                    object_directory /
                    f"{index:03d}_{input_path.stem}.o"
                )
                _run_command(
                    [
                        c_compiler,
                        "-std=c11",
                        "-O2",
                        "-fPIC",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wpedantic",
                        "-Wno-unused-parameter",
                        "-fno-fast-math",
                        "-ffp-contract=off",
                        "-fexcess-precision=standard",
                        *compile_options,
                        "-c",
                        str(input_path),
                        "-o",
                        str(object_path),
                    ]
                )
                objects.append(str(object_path))
            elif suffix in (".cc", ".cpp", ".cxx"):
                object_path = (
                    object_directory /
                    f"{index:03d}_{input_path.stem}.o"
                )
                _run_command(
                    [
                        cxx_compiler,
                        "-std=c++17",
                        "-O2",
                        "-fPIC",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wpedantic",
                        "-Wno-unused-parameter",
                        *compile_options,
                        "-c",
                        str(input_path),
                        "-o",
                        str(object_path),
                    ]
                )
                objects.append(str(object_path))
            elif suffix in (
                ".o",
                ".obj",
                ".a",
                ".so",
                ".dylib",
            ):
                objects.append(str(input_path))
            else:
                raise RuntimeError(
                    f"unsupported TVM export input: {input_path}"
                )

        runtime_directories = list(
            dict.fromkeys(path.parent for path in runtime_libraries)
        )
        link_command = [
            cxx_compiler,
            "-shared",
            "-fPIC",
            "-o",
            output,
            *objects,
            *(str(path) for path in runtime_libraries),
            "-lm",
        ]
        link_command.extend(
            f"-Wl,-rpath,{directory}"
            for directory in runtime_directories
        )
        _run_command(link_command)

    return fcompile


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmMixedHostCModelEndToEndTests(unittest.TestCase):
    def test_mixed_host_and_saturating_npu_add(self) -> None:
        target_kind = "llvm" if tvm.runtime.enabled("llvm") else "c"
        c_compiler = shutil.which("cc")
        cxx_compiler = shutil.which("c++")
        if c_compiler is None or cxx_compiler is None:
            self.skipTest("C and C++ compilers are required")

        driver = REPOSITORY / "driver"
        cmodel = REPOSITORY / "cmodel"
        common = cmodel / "examples" / "common"
        platform_source = (
            COMPILER / "tests" /
            "tvm_mixed_host_cmodel_platform.c"
        )

        with tempfile.TemporaryDirectory() as temporary:
            temporary_directory = Path(temporary)
            artifact_directory = temporary_directory / "artifacts"
            base_callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=artifact_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            descriptions: list[dict] = []
            artifacts: list[dict] = []

            def artifact_callback(description, options):
                descriptions.append(description)
                artifact = base_callback(description, options)
                artifacts.append(artifact)
                return artifact

            previous_callback = set_artifact_callback(
                artifact_callback
            )
            try:
                partitioned = partition_for_transformer_npu(
                    _build_mixed_module()
                )
                lowered = relax.transform.RunCodegen(
                    {
                        "transformer_npu": {
                            "array_rows": 16,
                            "array_cols": 16,
                        }
                    }
                )(partitioned)
            finally:
                set_artifact_callback(previous_callback)

            self.assertEqual(len(descriptions), 2)
            self.assertEqual(len(artifacts), 2)
            self.assertEqual(
                sorted(
                    node["op"]
                    for description in descriptions
                    for node in description["nodes"]
                ),
                ["relax.add", "relax.matmul"],
            )
            add_description = next(
                description
                for description in descriptions
                if description["nodes"][0]["op"] == "relax.add"
            )
            self.assertTrue(
                add_description["nodes"][0]["attrs"]["saturate_enable"]
            )

            generated_sources = []
            manifests = []
            for artifact in artifacts:
                artifact_key = artifact["artifact_key"]
                model_source = (
                    artifact_directory /
                    f"{artifact_key}_model.c"
                )
                entry_source = (
                    artifact_directory /
                    f"{artifact_key}.tvm_entry.c"
                )
                manifest_path = (
                    artifact_directory /
                    f"{artifact_key}.manifest.json"
                )
                self.assertEqual(artifact["c_source"], "")
                self.assertGreater(artifact["command_count"], 0)
                self.assertTrue(model_source.is_file())
                self.assertTrue(entry_source.is_file())
                self.assertTrue(manifest_path.is_file())
                generated_sources.extend((model_source, entry_source))
                manifests.append(json.loads(manifest_path.read_text()))

            self.assertEqual(
                sorted(
                    operator["type"]
                    for manifest in manifests
                    for operator in manifest["high_level_operators"]
                ),
                ["Add", "MatMul"],
            )

            executable = relax.build(
                lowered,
                tvm.target.Target(target_kind),
            )
            driver_sources = sorted(
                (driver / "src").glob("*.c")
            )
            cmodel_sources = sorted(
                (cmodel / "src").glob("*.c")
            )
            addon_sources = [
                *generated_sources,
                *driver_sources,
                *cmodel_sources,
                common / "cmodel_driver_backend.c",
                platform_source,
            ]
            self.assertTrue(
                all(source.is_file() for source in addon_sources)
            )

            library_path = (
                temporary_directory /
                "tvm_mixed_host_cmodel.so"
            )
            export_workspace = temporary_directory / "tvm-export"
            export_workspace.mkdir()
            executable.export_library(
                str(library_path),
                fcompile=_make_joint_fcompile(
                    c_compiler,
                    cxx_compiler,
                    temporary_directory / "objects",
                    _tvm_runtime_libraries(),
                ),
                addons=[
                    str(source) for source in addon_sources
                ],
                workspace_dir=str(export_workspace),
                options=[
                    f"-I{artifact_directory}",
                    f"-I{driver / 'include'}",
                    f"-I{driver / 'src'}",
                    f"-I{cmodel / 'include'}",
                    f"-I{cmodel / 'src'}",
                    f"-I{common}",
                ],
            )
            self.assertTrue(library_path.is_file())

            native_library = ctypes.CDLL(
                str(library_path),
                mode=ctypes.RTLD_GLOBAL,
            )
            initialize = native_library.tvm_npu_test_platform_init
            initialize.argtypes = []
            initialize.restype = ctypes.c_int
            shutdown = native_library.tvm_npu_test_platform_shutdown
            shutdown.argtypes = []
            shutdown.restype = None
            counter_names = (
                "submitted_bursts",
                "submitted_beats",
                "responses",
                "cache_clean_calls",
                "cache_invalidate_calls",
                "allocation_count",
                "free_count",
                "lock_count",
                "unlock_count",
                "cycles",
            )
            counters = {}
            for name in counter_names:
                function = getattr(
                    native_library,
                    f"tvm_npu_test_{name}",
                )
                function.argtypes = []
                function.restype = ctypes.c_uint64
                counters[name] = function

            self.assertEqual(initialize(), 0)
            try:
                loaded = tvm.runtime.load_module(
                    str(library_path)
                )
                vm = relax.VirtualMachine(loaded, tvm.cpu())
                result = vm["main"](
                    tvm.runtime.tensor(INPUT, tvm.cpu()),
                    tvm.runtime.tensor(ADDEND, tvm.cpu()),
                )
                expected = (
                    INPUT.astype(np.int32) @
                    WEIGHT.astype(np.int32) +
                    BIAS
                )
                np.testing.assert_array_equal(
                    result[0].numpy(),
                    expected,
                )
                saturated_expected = np.clip(
                    INPUT.astype(np.int16) + ADDEND.astype(np.int16),
                    -128,
                    127,
                ).astype(np.int8)
                np.testing.assert_array_equal(
                    result[1].numpy(),
                    saturated_expected,
                    err_msg=(
                        "counters="
                        + repr(
                            {
                                name: function()
                                for name, function in counters.items()
                            }
                        )
                    ),
                )

                self.assertGreater(
                    counters["submitted_bursts"](),
                    0,
                )
                self.assertGreaterEqual(
                    counters["submitted_beats"](),
                    sum(
                        artifact["command_count"]
                        for artifact in artifacts
                    ) * 2,
                )
                self.assertGreater(counters["responses"](), 0)
                self.assertGreater(
                    counters["cache_clean_calls"](),
                    0,
                )
                self.assertGreater(
                    counters["cache_invalidate_calls"](),
                    0,
                )
                self.assertEqual(
                    counters["allocation_count"](),
                    2,
                )
                self.assertEqual(counters["free_count"](), 2)
                self.assertEqual(counters["lock_count"](), 2)
                self.assertEqual(counters["unlock_count"](), 2)
                self.assertGreater(counters["cycles"](), 0)
            finally:
                shutdown()


if __name__ == "__main__":
    unittest.main()
