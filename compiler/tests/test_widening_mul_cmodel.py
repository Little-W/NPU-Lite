from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRADITIONAL = ROOT / "traditional"
sys.path.insert(0, str(TRADITIONAL))

import npu_model_compiler as compiler


def widening_mul_model(dtype: str) -> dict:
    return {
        "schema_version": 1,
        "model": {"name": f"widening_mul_{dtype}"},
        "inputs": [
            {"name": "left", "shape": [2, 8], "dtype": dtype},
            {"name": "right", "shape": [2, 8], "dtype": dtype},
        ],
        "constants": [],
        "operators": [
            {
                "name": "product",
                "type": "Mul",
                "inputs": ["left", "right"],
                "outputs": ["product"],
                "attributes": {"output_dtype": "int32"},
            }
        ],
        "outputs": ["product"],
    }


class WideningMulCModelTests(unittest.TestCase):
    def test_compiler_package_runs_widening_mul_in_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        repository = ROOT.parent
        cmodel = repository / "cmodel"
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
            with self.subTest(dtype="int4"):
                int4_dir = base / "int4"
                int4_dir.mkdir()
                int4_source = int4_dir / "mul.json"
                int4_source.write_text(
                    json.dumps(widening_mul_model("int4")),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(
                    compiler.npu_assembler.CompileError,
                    "shared Matrix PE multiplication supports INT8/INT16 operands",
                ):
                    compiler.output_artifacts(
                        int4_source,
                        compiler.TargetConfig(),
                        False,
                    )

            for dtype, input_bits in (("int8", 8), ("int16", 16)):
                with self.subTest(dtype=dtype):
                    case_directory = base / dtype
                    case_directory.mkdir()
                    source_path = case_directory / "mul.json"
                    source_path.write_text(
                        json.dumps(widening_mul_model(dtype)),
                        encoding="utf-8",
                    )
                    files, result = compiler.output_artifacts(
                        source_path,
                        compiler.TargetConfig(),
                        False,
                    )
                    for name, content in files.items():
                        (case_directory / name).write_bytes(content)

                    operations = result.runtime["operations"]
                    mul_index = next(
                        index
                        for index, operation in enumerate(operations)
                        if operation["engine"] == "vector"
                        and operation["opcode"] == "MUL"
                    )
                    self.assertTrue(
                        any(
                            index < mul_index
                            and operation["engine"] == "dma"
                            and operation["opcode"] == "COPY_1D"
                            and operation["name"].startswith(
                                "__load_input_"
                            )
                            for index, operation in enumerate(operations)
                        )
                    )
                    self.assertTrue(
                        any(
                            index > mul_index
                            and operation["engine"] == "dma"
                            and operation["opcode"] == "COPY_1D"
                            and operation["name"].startswith(
                                "__store_output_"
                            )
                            for index, operation in enumerate(operations)
                        )
                    )
                    self.assertEqual(
                        result.tensors["product"].dtype,
                        "int32",
                    )

                    runner = case_directory / "widening_mul_runner"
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
                            f"-DTEST_INPUT_BITS={input_bits}",
                            "-I",
                            str(cmodel / "include"),
                            "-I",
                            str(case_directory),
                            str(
                                ROOT
                                / "tests"
                                / "widening_mul_cmodel_runner.c"
                            ),
                            str(case_directory / "mul_model.c"),
                            str(cmodel_library),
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
                        f"INT{input_bits} widening Mul: 16/16",
                        completed.stdout,
                    )


if __name__ == "__main__":
    unittest.main()
