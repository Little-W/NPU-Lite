from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
sys.path.insert(0, str(ROOT))

import matrix_dip_tiling
import model_artifacts
import npu_model_compiler as compiler


def matmul_model(
    dtype: str,
    m: int,
    k: int,
    n: int,
    *,
    output_dtype: str = "int32",
    attributes: dict[str, object] | None = None,
) -> dict:
    fields: dict[str, object] = {"output_dtype": output_dtype}
    if attributes is not None:
        fields.update(attributes)
    weights = [
        (reduction * 5 + column * 3) % 7 - 3
        for reduction in range(k)
        for column in range(n)
    ]
    return {
        "schema_version": 1,
        "model": {"name": f"dip_{dtype}_{m}_{k}_{n}"},
        "inputs": [
            {"name": "x", "shape": [m, k], "dtype": dtype},
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [k, n],
                "dtype": dtype,
                "data": weights,
            }
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["y"],
                "attributes": fields,
            }
        ],
        "outputs": ["y"],
    }


def matrix_compute_tasks(
    result: compiler.CompilationResult,
) -> list[compiler.VirtualTask]:
    return [
        task
        for task in result.tasks
        if task.engine == "matrix"
        and task.opcode
        in ("GEMM", "BMM", "GEMM_ACCUM", "GEMM_ACCUM_HOLD")
    ]


class MatrixDiPTilingTests(unittest.TestCase):
    def test_profiles_match_dispatch_dimensions(self) -> None:
        self.assertEqual(
            matrix_dip_tiling.PROFILES["int8"].as_dict(),
            {
                "dtype": "int8",
                "m": 16,
                "n": 16,
                "k_grain": 16,
                "preferred_k": 16,
                "maximum_k": 64,
            },
        )
        self.assertEqual(
            matrix_dip_tiling.PROFILES["int16"].as_dict(),
            {
                "dtype": "int16",
                "m": 16,
                "n": 16,
                "k_grain": 16,
                "preferred_k": 16,
                "maximum_k": 64,
            },
        )

    def test_direct_tasks_are_reported_as_eligible(self) -> None:
        cases = (
            ("int8", 16, 16, 16),
            ("int8", 16, 32, 16),
            ("int16", 16, 16, 16),
        )
        for dtype, m, k, n in cases:
            with self.subTest(dtype=dtype, m=m, k=k, n=n):
                result = compiler.compile_model_document(
                    matmul_model(dtype, m, k, n),
                    compiler.TargetConfig(),
                )
                tasks = matrix_compute_tasks(result)
                self.assertEqual(len(tasks), 1)
                task = tasks[0]
                self.assertEqual(task.name, "projection")
                self.assertEqual(task.opcode, "GEMM")
                self.assertEqual(
                    (
                        task.descriptor["matrix"]["m"],
                        task.descriptor["matrix"]["n"],
                        task.descriptor["matrix"]["k"],
                    ),
                    (m, n, k),
                )
                self.assertEqual(
                    task.planning["dip_fast_path"]["reason"],
                    "eligible",
                )
                self.assertTrue(
                    task.planning["dip_fast_path"]["eligible"]
                )
                self.assertEqual(
                    result.runtime["matrix_dip_fast_path"],
                    {
                        "compute_task_count": 1,
                        "eligible_task_count": 1,
                        "fallback_task_count": 0,
                        "fallback_reasons": {},
                    },
                )

    def test_divisible_m_and_n_are_split_into_fast_tasks(self) -> None:
        for dtype, m, k, n, tile in (
            ("int8", 32, 16, 32, (16, 16)),
            ("int16", 32, 16, 32, (16, 16)),
        ):
            with self.subTest(dtype=dtype):
                result = compiler.compile_model_document(
                    matmul_model(dtype, m, k, n),
                    compiler.TargetConfig(),
                )
                tasks = matrix_compute_tasks(result)
                self.assertEqual(len(tasks), 4)
                self.assertEqual(
                    {
                        (
                            task.descriptor["matrix"]["m"],
                            task.descriptor["matrix"]["n"],
                            task.descriptor["matrix"]["k"],
                        )
                        for task in tasks
                    },
                    {(tile[0], tile[1], k)},
                )
                self.assertTrue(
                    all(
                        task.planning["dip_fast_path"]["eligible"]
                        for task in tasks
                    )
                )
                self.assertTrue(
                    all(
                        task.planning["dip_output_tiling"]["method"]
                        == "automatic_output_tiling"
                        for task in tasks
                    )
                )
                self.assertEqual(
                    result.runtime["matrix_dip_fast_path"],
                    {
                        "compute_task_count": 4,
                        "eligible_task_count": 4,
                        "fallback_task_count": 0,
                        "fallback_reasons": {},
                    },
                )

    def test_nonmatching_shapes_keep_the_direct_task(self) -> None:
        cases = (
            (
                matmul_model("int8", 8, 16, 16),
                "output_tile_shape_mismatch",
            ),
            (
                matmul_model("int8", 16, 10, 16),
                "reduction_granularity_mismatch",
            ),
            (
                matmul_model(
                    "int8", 16, 16, 16, output_dtype="int8"
                ),
                "output_dtype_not_int32",
            ),
        )
        for document, reason in cases:
            with self.subTest(reason=reason):
                result = compiler.compile_model_document(
                    document, compiler.TargetConfig()
                )
                tasks = matrix_compute_tasks(result)
                self.assertEqual(len(tasks), 1)
                self.assertEqual(tasks[0].name, "projection")
                self.assertFalse(
                    tasks[0].planning["dip_fast_path"]["eligible"]
                )
                self.assertEqual(
                    tasks[0].planning["dip_fast_path"]["reason"],
                    reason,
                )
                self.assertEqual(
                    result.runtime["matrix_dip_fast_path"][
                        "fallback_reasons"
                    ],
                    {reason: 1},
                )

    def test_explicit_block_sizes_are_not_replaced(self) -> None:
        result = compiler.compile_model_document(
            matmul_model(
                "int8",
                16,
                16,
                16,
                attributes={
                    "block_m": 8,
                    "block_n": 8,
                    "block_k": 16,
                },
            ),
            compiler.TargetConfig(),
        )
        tasks = matrix_compute_tasks(result)
        self.assertEqual(len(tasks), 4)
        self.assertTrue(
            all(
                (
                    task.descriptor["matrix"]["m"],
                    task.descriptor["matrix"]["n"],
                    task.descriptor["matrix"]["k"],
                )
                == (8, 8, 16)
                for task in tasks
            )
        )
        self.assertTrue(
            all(
                task.planning["dip_fast_path"]["reason"]
                == "output_tile_shape_mismatch"
                for task in tasks
            )
        )

    def test_automatic_tiles_run_in_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [
                make,
                "-C",
                str(cmodel),
                "build/libnpu_cmodel.a",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for dtype, bits, m, k, n in (
                ("int8", 8, 16, 16, 16),
                ("int16", 16, 16, 16, 16),
            ):
                with self.subTest(dtype=dtype):
                    result = compiler.compile_model_document(
                        matmul_model(dtype, m, k, n),
                        compiler.TargetConfig(),
                    )
                    case = base / dtype
                    case.mkdir()
                    (case / "dip_model.h").write_bytes(
                        model_artifacts.build_model_c_header(
                            "dip", result
                        )
                    )
                    (case / "dip_model.c").write_bytes(
                        model_artifacts.build_model_c_source(
                            "dip", result
                        )
                    )
                    runner = case / "dip_tiled_cmodel_runner"
                    subprocess.run(
                        [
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
                            f"-DTEST_ROWS={m}u",
                            f"-DTEST_REDUCTION={k}u",
                            f"-DTEST_COLUMNS={n}u",
                            f"-DTEST_DTYPE_BITS={bits}",
                            "-I",
                            str(cmodel / "include"),
                            "-I",
                            str(case),
                            str(
                                ROOT
                                / "tests"
                                / "dip_tiled_cmodel_runner.c"
                            ),
                            str(case / "dip_model.c"),
                            str(cmodel_library),
                            "-lm",
                            "-o",
                            str(runner),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    subprocess.run(
                        [str(runner)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )


if __name__ == "__main__":
    unittest.main()
