from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER / "tvm_backend"))
sys.path.insert(0, str(COMPILER / "traditional"))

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


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmRelaxPartitionTests(unittest.TestCase):
    @staticmethod
    def _external_functions(mod) -> list:
        return [
            function
            for _, function in mod.functions.items()
            if getattr(function, "attrs", None) is not None
            and function.attrs.get("Codegen") == "transformer_npu"
        ]

    def test_wraparound_add_and_relu_are_partitioned(
        self,
    ) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        assert set_artifact_callback is not None
        builder = relax.BlockBuilder()
        left = relax.Var(
            "left",
            relax.TensorType((2, 8), "int8"),
        )
        right = relax.Var(
            "right",
            relax.TensorType((2, 8), "int8"),
        )
        with builder.function("main", [left, right]):
            with builder.dataflow():
                summed = builder.emit(relax.op.add(left, right))
                output = builder.emit(relax.op.nn.relu(summed))
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        descriptions: list[dict] = []

        def artifact_callback(description: dict, _options: dict) -> dict:
            descriptions.append(description)
            ordinal = len(descriptions)
            return {
                "entry_symbol": f"test_npu_entry_{ordinal}",
                "artifact_key": f"test_npu_artifact_{ordinal}",
                "c_source": "",
                "runtime_input_count": len(description["inputs"]),
                "runtime_output_count": 1,
            }

        partitioned = partition_for_transformer_npu(builder.get())
        previous = set_artifact_callback(artifact_callback)
        try:
            relax.transform.RunCodegen({"transformer_npu": {}})(partitioned)
        finally:
            set_artifact_callback(previous)

        selected = [
            node
            for description in descriptions
            for node in description["nodes"]
        ]
        self.assertEqual(
            [node["op"] for node in selected],
            ["relax.add", "relax.nn.relu"],
        )
        self.assertFalse(selected[0]["attrs"]["saturate_enable"])

    def test_float_complex_call_remains_on_cpu(self) -> None:
        assert relax is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var(
            "source",
            relax.TensorType((2, 8), "float32"),
        )
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(relax.op.nn.softmax(source, axis=-1))
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(self._external_functions(partitioned), [])

    def test_narrowing_matmul_remains_on_cpu(self) -> None:
        assert tvm is not None
        assert relax is not None
        assert partition_for_transformer_npu is not None
        builder = relax.BlockBuilder()
        source = relax.Var(
            "source",
            relax.TensorType((2, 4), "int8"),
        )
        weight = relax.const(
            np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.int8)
        )
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.matmul(source, weight, out_dtype="int8")
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)

        partitioned = partition_for_transformer_npu(builder.get())
        self.assertEqual(self._external_functions(partitioned), [])


if __name__ == "__main__":
    unittest.main()
